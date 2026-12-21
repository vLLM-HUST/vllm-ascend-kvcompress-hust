# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from runtime_fakes import host_config
from safetensors.torch import save_file
from test_stateful import _scheduler

from vllm_ascend_kvcompress.methods import create_backend
from vllm_ascend_kvcompress.methods.aoh.attention import Span, forward_group
from vllm_ascend_kvcompress.methods.aoh.classification import (
    classify,
    generate,
    load_table,
    score_layer,
)
from vllm_ascend_kvcompress.methods.aoh.config import AoHConfig, Window
from vllm_ascend_kvcompress.methods.aoh.pages import (
    Allocation,
    Layout,
    PageStore,
    shard,
)
from vllm_ascend_kvcompress.methods.base import LayerCache, ModelShape

SHAPE = ModelShape(
    "qwen3_5_moe_text", 8, 4, 2, 4, 10000, False, attention_layer_indices=(3, 7)
)


def test_window_and_growth():
    window = Window()
    for length in (1, 128, 512):
        assert window.ranges(length) == ((0, length),)
    for length, start in [
        (513, 129),
        (4096, 3712),
        (5120, 4736),
        (5121, 4736),
        (8192, 7500),
        (16384, 14873),
        (32768, 29619),
    ]:
        assert window.ranges(length) == ((0, 128), (start, length))
    for length in range(1, 32769):
        assert window.start(length) >= window.start(length - 1)
        assert window.budget(length) == min(length, max(512, (length + 9) // 10))
    for bad in (
        {"min_window_tokens": 128},
        {"prefix_tokens": True},
        {"window_ratio": -0.1},
        {"window_ratio": 1.2},
        {"window_ratio": "0.2"},
    ):
        with pytest.raises(ValueError):
            AoHConfig.parse({"table_dir": "example", **bad})


def test_gate_and_gqa_match_direct_svd():
    gen = torch.Generator().manual_seed(111)
    query = torch.randn(4, 2, 4, 12, generator=gen)
    key = torch.randn(2, 4, 12, generator=gen)
    query[:, 1] = torch.nan
    scores = score_layer(query.flatten(0, 2), key.flatten(0, 1), SHAPE, True)
    for i, score in enumerate(scores):
        s = torch.linalg.svdvals(key[i // 2].double().T @ query[i, 0].double())
        p = s / s.sum()
        assert score == pytest.approx(
            torch.exp(-torch.special.xlogy(p, p).sum()).item(), rel=1e-5
        )
    _, labels = classify(np.array([[3, 1, 2, 2], [4, 3, 1, 1]]), 2, 1)
    assert labels.tolist() == [[1, 0], [0, 1]]
    assert shard(labels, 2, 1).tolist() == [[0], [1]]


def test_offline_artifacts_and_weight_validation(tmp_path):
    text = dict(
        model_type=SHAPE.model_type,
        num_hidden_layers=8,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        head_dim=4,
        num_key_value_heads=2,
        num_attention_heads=4,
        hidden_size=12,
        attn_output_gate=True,
    )
    text["layer_types"] *= 2
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}))
    weights = {
        f"model.language_model.layers.{i}.self_attn.{kind}_proj.weight": torch.randn(
            rows, 12
        )
        for i in (3, 7)
        for kind, rows in (("q", 32), ("k", 8))
    }
    save_file(weights, tmp_path / "model.safetensors")
    generate(tmp_path, tmp_path / "table")
    table = load_table(tmp_path / "table", tmp_path, SHAPE, verify_weights=True)
    assert table.shape == (2, 2)
    assert table.sum(1).tolist() == [1, 1]
    with pytest.raises(ValueError, match="layer mapping"):
        load_table(
            tmp_path / "table", tmp_path, replace(SHAPE, attention_layer_indices=(1, 3))
        )
    next(iter(weights.values())).zero_()
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="fingerprint"):
        load_table(tmp_path / "table", tmp_path, SHAPE, verify_weights=True)
    (tmp_path / "table/head_classification.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_table(tmp_path / "table", tmp_path, SHAPE)


def _reference(q, k, v, window):
    length = len(q)
    rows = torch.arange(1, length + 1)[:, None]
    cols = torch.arange(length)[None, :]
    visible = cols < rows
    if window:
        n, d = window.ratio.as_integer_ratio()
        budgets = ((rows * n + d - 1) // d).clamp_min(window.minimum)
        visible &= (cols < window.prefix) | (cols >= rows - budgets + window.prefix)
    score = torch.einsum("thd,sd->ths", q, k) * 0.5
    prob = score.masked_fill(~visible[:, None, :], -torch.inf).softmax(-1)
    return torch.einsum("ths,sd->thd", prob, v)


def _caches(pages, width):
    def cache():
        return torch.full((pages, 130, width, 4), torch.nan)[:, :128]

    return tuple(
        LayerCache(f"model.layers.{i}.self_attn", i, cache(), cache()) for i in (3, 7)
    )


@pytest.mark.parametrize(
    "window",
    [Window(), Window(13, 36, Fraction(1, 5)), Window(0, 16, Fraction(0)), None],
)
@pytest.mark.parametrize(
    "chunks", [[1050], [17, 111, 385, 510, 26, 1], [499] + [1] * 551]
)
def test_paged_prefill_and_decode_match_dense(window, chunks):
    labels = np.array([[0, 1], [1, 0]])
    layout = Layout.build(labels, window or Window(), sum(chunks))
    store = PageStore(_caches(12, 2), layout, 1)
    blocks = np.array([9, 2, 8, 3, 7, 4, 6, 5, 1])
    gen = torch.Generator().manual_seed(999)
    q = torch.randn(sum(chunks), 2, 4, generator=gen)
    k, v = torch.randn(2, sum(chunks), 4, generator=gen)
    expected = _reference(q, k, v, window)
    begin = 0
    outputs = []
    for size in chunks:
        span = Span(0, size, begin, blocks)
        sl = slice(begin, begin + size)
        outputs.append(
            forward_group(
                store,
                1 if window is None else 0,
                span,
                window,
                q[sl],
                k[sl],
                v[sl],
                0.5,
            )
        )
        begin += size
    torch.testing.assert_close(torch.cat(outputs), expected, atol=2e-6, rtol=1e-5)


def _backend():
    config = host_config()
    config.model_config.model = "local"
    config.model_config.enforce_eager = True
    config.model_config.max_model_len = 32768
    config.model_config.is_hybrid = True
    config.model_config.hf_text_config.model_type = SHAPE.model_type
    backend = create_backend("aoh", {"table_dir": "unused"}, config, SHAPE)
    backend.labels = np.array([[1, 0], [0, 1]])
    backend.table = lambda: backend.labels
    return backend


def test_allocation_tp_skew_and_scheduler():
    labels = np.array([[1, 0]] * 9 + [[0, 1]])
    alloc = Allocation(labels, 2, Window(), 32768)
    assert 0.9 * 32768 < alloc.physical_tokens(32768) < 32768
    for rank in (0, 1):
        layout = Layout.build(shard(labels, 2, rank), Window(), 32768)
        assert np.all(layout.capacity <= alloc.capacity)
    scheduler, manager, _ = _scheduler(
        block_size=32768, attention_block_size=2048, hybrid_model_type=SHAPE.model_type
    )
    manager.allocate_new_blocks = lambda rid, n, main: (n, main)
    manager.get_num_blocks_to_allocate = lambda rid, n, *args, **kwargs: n
    state = _backend().create_scheduler(scheduler)
    target = state.allocation.physical_tokens(32768)
    assert 18022 <= target < 20480
    assert manager.allocate_new_blocks("r", 32768, 32768) == (target, target)
    assert manager.get_num_blocks_to_allocate("r", 32768, (), 0, 0, 32768) == target
    assert not state.pending


def test_mixed_requests_reorder_and_preemption():
    backend = _backend()
    provider = backend.create_provider()
    provider.method = backend.create_method()
    caches = _caches(36, 2)
    context = {
        cache.name: NS(
            impl=NS(
                num_heads=4,
                num_kv_heads=2,
                head_size=4,
                scale=0.5,
                forward=lambda: None,
            ),
            attn_backend=NS(forward_includes_kv_cache_update=True),
        )
        for cache in caches
    }
    slots = torch.zeros(16, dtype=torch.int32)
    batch = NS(
        req_ids=[],
        num_computed_tokens_cpu=[],
        block_table=NS(block_tables=[NS(slot_mapping=NS(gpu=slots))]),
    )
    runner = NS(
        compilation_config=NS(static_forward_context=context),
        input_batch=batch,
        requests={"a": NS(block_ids=([3, 1],)), "b": NS(block_ids=([2],))},
    )
    provider.runner = runner
    provider.layer_caches = caches
    provider.scheduler_block_size = 1152
    provider.cache_blocks_per_scheduler_block = 9
    provider.method.bind_model_runner(runner, caches[::-1])
    provider.after_cache_bind()
    assert (slots == -1).all()
    assert provider.physical_positions_for_slot_mapping(slots) is None
    gen = torch.Generator().manual_seed(12)
    data = {}
    for request, length in [("a", 1600), ("b", 532)]:
        for layer in range(2):
            q = torch.randn(length, 4, 4, generator=gen)
            k, v = torch.randn(2, length, 2, 4, generator=gen)
            expected = torch.cat(
                [
                    _reference(
                        q[:, i * 2 : i * 2 + 2],
                        k[:, i],
                        v[:, i],
                        None if label else Window(),
                    )
                    for i, label in enumerate(backend.labels[layer])
                ],
                dim=1,
            )
            data[request, layer] = (q, k, v, expected)

    def run(ids, begins, counts):
        batch.req_ids = ids
        batch.num_computed_tokens_cpu = begins
        step = NS(num_scheduled_tokens=dict(zip(ids, counts, strict=True)))
        provider.before_execute_model(step)
        provider.after_attention_metadata(None, sum(counts), len(ids))
        for i, cache in enumerate(caches):
            chunks = [
                tuple(t[b : b + c] for t in data[r, i])
                for r, b, c in zip(ids, begins, counts, strict=True)
            ]
            q, k, v, expected = (
                torch.cat(parts) for parts in zip(*chunks, strict=True)
            )
            layer = context[cache.name]
            out = layer.impl.forward(
                layer,
                q,
                k,
                v,
                None,
                NS(causal=True, attn_mask=None),
                output=torch.empty_like(q),
            )
            torch.testing.assert_close(out, expected, atol=3e-6, rtol=1e-5)
        provider.after_execute_model(step, None)

    run(["a", "b"], [0, 0], [1100, 531])
    run(["b", "a"], [531, 1100], [1, 499])
    run(["a"], [1599], [1])
    provider.before_update_states(
        NS(
            finished_req_ids={"b"},
            preempted_req_ids={"a"},
            scheduled_cached_reqs=NS(resumed_req_ids=set()),
        )
    )
    assert provider.lengths == {}
    with pytest.raises(RuntimeError, match="history missing"):
        run(["a"], [800], [1])
    run(["a"], [0], [1600])
    provider.on_step_error(NS(num_scheduled_tokens={"a": 1600}))
    assert provider.lengths == {}


@pytest.mark.parametrize("rank", [0, 1])
def test_tp_rank_packed_storage_survives_window_growth(rank):
    labels = np.array([[0, 1]] * 9 + [[1, 0]])
    limit = 8192
    allocation = Allocation(labels, 2, Window(), limit)
    local = shard(labels, 2, rank)
    layout = Layout.build(local, Window(), limit)
    # 2048-token manager pages, physically discontiguous and out of order.
    factor = 16
    blocks = np.array([4, 2, 1, 3])

    def plane():
        return torch.full((80, 128, 1, 2), -1, dtype=torch.float32)

    caches = tuple(LayerCache(str(i), 4 * i + 3, plane(), plane()) for i in range(10))
    store = PageStore(caches, layout, factor)
    begin = 0
    for end in [512, 513, 1901, 4096, 5120, 5121, 7300, 8192]:
        active = blocks[: (allocation.physical_tokens(end) + 2047) // 2048]
        for head, label in enumerate(local[:, 0]):
            token = torch.arange(begin, end, dtype=torch.float32)
            k = torch.stack((token, torch.full_like(token, head)), dim=1)
            start = max(128, end - max(512, (end + 9) // 10) + 128)
            keep = np.arange(begin, end)
            if not label:
                keep = keep[(keep < 128) | (keep >= start)]
            store.write(active, head, keep, begin, k, -k)
        for head, label in enumerate(local[:, 0]):
            positions = np.arange(end)
            if not label:
                positions = positions[(positions < 128) | (positions >= start)]
            k, v = store.read(active, head, positions)
            assert k[:, 0].tolist() == positions.tolist()
            assert torch.all(k[:, 1] == head)
            torch.testing.assert_close(v, -k)
        begin = end


@pytest.mark.parametrize("invalid", ["apc", "graph", "mtp"])
def test_fail_closed_before_loading_checkpoint(invalid):
    backend = _backend()
    config = backend.vllm_config
    if invalid == "apc":
        config.cache_config.enable_prefix_caching = True
    if invalid == "graph":
        config.model_config.enforce_eager = False
    if invalid == "mtp":
        config.speculative_config = NS(method="mtp")
    with pytest.raises(ValueError, match="AoH"):
        create_backend("aoh", {"table_dir": "unused"}, config, SHAPE)


def test_tp2_projection_exchange_and_capacity(monkeypatch):
    import vllm.distributed as dist

    from vllm_ascend_kvcompress.methods.aoh.balance import balance, exchange_shards

    labels = np.array([[0, 1]] * 9 + [[1, 0]], dtype=np.uint8)
    balanced, swaps = balance(labels)
    assert len(swaps) == 4
    assert balanced.sum(0).tolist() == [5, 5]
    assert labels.sum(0).tolist() == [1, 9]
    assert balance(balanced)[1] == ()
    plan = Allocation(balanced, 2, Window(), 32768)
    assert plan.physical_tokens(32768) < Allocation(
        labels, 2, Window(), 32768
    ).physical_tokens(32768)
    # Two complete projections change ownership together. The model's TP
    # sum must still associate each output column with its original QKV.
    layers = tuple(range(3, 40, 4))
    name = "model.layers.3.self_attn.attn"
    attn = NS(layer_name=name)
    gen = torch.Generator().manual_seed(4)
    weights = [
        torch.randn(2, 8, 4, generator=gen).half(),
        torch.randn(2, 4, 2, generator=gen).half(),
    ]
    contributions = []
    for rank in range(2):
        gathered = iter(weights)

        def gather(x, dim, weights_iter=gathered, r=rank):
            pair = next(weights_iter)
            torch.testing.assert_close(pair[r], x)
            return torch.cat(pair.unbind(), dim=dim)

        group = NS(rank_in_group=rank, world_size=2, all_gather=gather)
        monkeypatch.setattr(dist, "get_tp_group", lambda g=group: g)
        qkv, o = (NS(weight=w[rank].clone()) for w in weights)
        module = NS(attn=attn, qkv_proj=qkv, o_proj=o)
        runner = NS(
            get_model=lambda m=module: NS(modules=lambda: [m]),
            compilation_config=NS(static_forward_context={name: attn}),
        )
        exchange_shards(runner, layers, (0,))
        torch.testing.assert_close(qkv.weight, weights[0][1 - rank])
        torch.testing.assert_close(o.weight, weights[1][1 - rank])
        contributions.append(o.weight.float() @ qkv.weight[:2].float())
    torch.testing.assert_close(
        sum(contributions), (weights[1].float() @ weights[0][:, :2].float()).sum(0)
    )


def test_full_decode_replay_refreshes_batch_without_python_attention():
    from vllm_ascend_kvcompress.methods.aoh.device import PagedAttention

    backend = _backend()
    cfg = backend.vllm_config
    cfg.compilation_config = NS(cudagraph_mode=NS(name="FULL_AND_PIECEWISE"))
    cfg.model_config.enforce_eager = False
    fast = create_backend(
        "aoh",
        {"table_dir": "unused", "implementation": "triton"},
        cfg,
        replace(SHAPE, head_dim=256, num_attention_heads=16),
    )
    assert fast.graph and fast.fast
    with pytest.raises(ValueError, match="eager"):
        create_backend(
            "aoh",
            {"table_dir": "unused", "implementation": "reference"},
            cfg,
            fast.model_shape,
        )
    provider = backend.create_provider()
    provider.method = backend.create_method()
    provider.layer_caches = _caches(12, 2)
    provider.attention_graph_mode = NS(name="FULL")
    table = torch.tensor([[1, 2], [3, 4], [0, 0], [0, 0]], dtype=torch.int32)
    provider.blocks = NS(
        block_table=NS(gpu=table), num_blocks_per_row=np.array([2, 2, 0, 0])
    )
    layout = Layout.build(backend.labels, Window(), 1024)
    provider.method.layout = layout
    paged = PagedAttention(
        provider.layer_caches, layout, backend.labels, Window(), 2, table, 4, 16
    )
    provider.method.paged = paged
    buffers = [
        paged.lengths,
        paged.tiles,
        paged.parts,
        paged.banks,
        paged.slots,
        paged.table,
    ]
    addresses = [t.data_ptr() for t in buffers]
    provider.after_attention_metadata(None, 4, 4)
    assert provider.method.capture_decode and not paged.lengths.any()
    batch = NS(req_ids=["a", "b"], num_computed_tokens_cpu=np.array([2, 4]))
    provider.runner = NS(seq_lens=torch.tensor([3, 5, 123, 111]), input_batch=batch)
    provider.lengths = {"a": 2, "b": 4}
    step = NS(num_scheduled_tokens={"a": 1, "b": 1})
    provider.before_execute_model(step)
    provider.after_attention_metadata(None, 2, 2)
    assert paged.lengths.tolist() == [3, 5, 0, 0]
    provider.after_execute_model(step, None)
    batch.req_ids = ["b"]
    batch.num_computed_tokens_cpu = np.array([5])
    provider.runner.seq_lens[0] = 6
    step.num_scheduled_tokens = {"b": 1}
    provider.before_execute_model(step)
    provider.after_attention_metadata(None, 1, 1)
    provider.after_execute_model(step, None)
    assert paged.lengths.tolist() == [6, 0, 0, 0]
    assert provider.lengths == {"a": 3, "b": 6}
    assert [t.data_ptr() for t in buffers] == addresses
    provider.before_execute_model(step)
    with pytest.raises(RuntimeError, match="single-token"):
        provider.after_attention_metadata(None, 2, 1)
