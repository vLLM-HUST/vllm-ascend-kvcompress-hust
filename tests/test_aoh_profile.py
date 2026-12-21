# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_aoh import _backend, _caches

from vllm_ascend_kvcompress.methods.aoh.config import ProfileOptions, Window
from vllm_ascend_kvcompress.methods.aoh.device import PagedAttention, decode_splits
from vllm_ascend_kvcompress.methods.aoh.pages import Layout
from vllm_ascend_kvcompress.methods.aoh.profile import Sample, work_stats


def test_profile_options(monkeypatch):
    assert not ProfileOptions.parse({}).enabled
    monkeypatch.setenv("KVCOMPRESS_PROFILE", "1")
    monkeypatch.setenv("KVCOMPRESS_PROFILE_LOG_EVERY", "3")
    opts = ProfileOptions.parse({"profile": False, "profile_detail": True})
    assert opts.enabled and opts.detail and opts.every == 3 and not opts.sync
    monkeypatch.setenv("KVCOMPRESS_PROFILE_LOG_EVERY", "0")
    with pytest.raises(ValueError, match="positive"):
        ProfileOptions.parse({})


@pytest.mark.parametrize(
    "window", [Window(), Window(0, 1, Fraction(0)), Window(3, 7, Fraction(1, 3))]
)
def test_logical_work_and_allocation(window):
    labels = np.array([[1, 0], [0, 1]])
    starts, counts = np.array([0, 510, 15000]), np.array([9, 18, 1])
    size = 1024
    stats = work_stats(labels, 0, 2, window, starts, counts, 160, size, (3, 7), True)
    dense = local = live = writes = 0
    for start, count in zip(starts.tolist(), counts.tolist(), strict=True):
        end = start + count
        for length in range(start + 1, end + 1):
            dense += length
            local += window.budget(length)
        live += end + window.budget(end)
        writes += count + sum(
            p >= start for a, b in window.ranges(end) for p in range(a, b)
        )
    assert stats["tp_kv_pairs"] == [dense + local] * 2
    assert stats["layers"]["7"]["tp_kv_pairs"] == [local, dense]
    assert stats["tp_layer_imbalance"] == pytest.approx((dense - local) / (dense * 2))
    assert stats["logical_kv_bytes"] == size * (dense + local)
    assert stats["live_kv_bytes"] == size * live
    assert stats["kv_write_bytes"] == size * writes
    assert stats["unused_kv_bytes"] == size * (160 * 128 * 2 - live)


def test_event_timing_waits_only_for_tail():
    records, waits = [], []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            records.append(self)

        def synchronize(self):
            waits.append(self)

        def elapsed_time(self, other):
            assert waits == [records[-1]]
            return records.index(other) - records.index(self)

    sample = Sample({"layers": {"7": {}}}, Event)
    outer = sample.start()
    sample.stop(sample.start(), "prefill", 0)
    sample.stop(sample.start(), "append", 0)
    sample.stop(outer, "model_forward")
    assert not waits
    result = sample.resolve((7,))
    assert result["npu_ms"] == {"prefill": 1, "append": 1, "model_forward": 5}
    assert result["layers"]["7"]["npu_ms"] == {"prefill": 1, "append": 1}


@pytest.mark.parametrize("sync", [False, True])
def test_profile_replay_sampling_and_abort(tmp_path, sync):
    backend = _backend()
    backend.config = replace(
        backend.config, profiling=ProfileOptions(True, True, sync, 2, str(tmp_path))
    )
    provider = backend.create_provider()
    method = provider.method = backend.create_method()
    method.rank = 0
    method.group = 2
    method.caches = provider.layer_caches = _caches(12, 2)
    table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    blocks = NS(
        slot_mapping=NS(gpu=torch.zeros(2)),
        block_table=NS(gpu=table),
        num_blocks_per_row=np.array([2, 2]),
    )
    batch = NS(
        req_ids=["secret"],
        num_computed_tokens_cpu=np.array([0]),
        block_table=NS(block_tables=[blocks]),
    )
    runner = provider.runner = NS(
        input_batch=batch, seq_lens=torch.tensor([1]), _model_forward=lambda n: n
    )
    method.layout = Layout.build(backend.labels, Window(), 256)
    provider.after_cache_bind()
    method.paged = PagedAttention(
        method.caches, method.layout, backend.labels, Window(), 2, table, 2, 16
    )
    provider.attention_graph_mode = NS(name="FULL")
    provider.after_attention_metadata(None, 2, 2)
    assert runner._model_forward(2) == 2 and not provider.profiler.counts
    step = NS(num_scheduled_tokens={"secret": 1})
    for i in range(3):
        batch.num_computed_tokens_cpu[0] = i
        runner.seq_lens[0] = i + 1
        provider.before_execute_model(step)
        provider.after_attention_metadata(None, 1, 1)
        assert method.paged.sample is None
        assert runner._model_forward(2) == 2
        provider.after_execute_model(step, None)
    batch.num_computed_tokens_cpu[0] = 250
    if provider.profiler.pool:
        provider.profiler.pool.shutdown()
    text = provider.profiler.path.read_text()
    assert "secret" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert [r["step"] for r in rows] == [1, 3]
    assert [r["max_context"] for r in rows] == [1, 3]
    for row in rows:
        assert row["padded_tokens"] == 2
        # Two padded rows times two local KV heads need eight splits.
        assert row["splits"] == 8
        assert row["partial_io_bytes"] == 2 * 4 * 8 * 2 * (4 + 2) * 8
        assert row["idle_split_fraction"] == 1 - (1 if row["step"] == 1 else 2) / 16
        assert row["full_replay"] and row["decode_replay_fraction"] == 1
        assert set(row["host_ms"]) == {"metadata", "model_forward"}
        assert "npu_ms" not in row and "host_ms" not in row["layers"]["3"]
    provider.profiler.counts["steps"] = 4
    provider.before_execute_model(step)
    with pytest.raises(RuntimeError, match="history"):
        provider.after_attention_metadata(None, 1, 1)
    provider.on_step_error(step)
    assert provider.profiler.sample is None


def test_split_plan_bounds():
    assert decode_splits(1, 1, 0) == decode_splits(1, 1, 64) == 1
    assert decode_splits(1, 1, 65) == 2
    assert decode_splits(1, 1) == 16
    assert decode_splits(32, 1) == decode_splits(2, 1) == 8
    assert decode_splits(16, 2) == 1
    for jobs in range(1, 512):
        for width in (1, 2):
            splits = decode_splits(jobs, width)
            if splits > 1:
                assert jobs * splits <= (256 if width == 1 else 64)


def test_reference_profile_layer_details(tmp_path):
    backend = _backend()
    backend.config = replace(
        backend.config, profiling=ProfileOptions(True, True, True, 1, str(tmp_path))
    )
    provider = backend.create_provider()
    method = provider.method = backend.create_method()
    method.caches = provider.layer_caches = _caches(4, 2)
    method.labels = backend.labels
    method.rank = 0
    method.group = 2
    method.layout = Layout.build(backend.labels, Window(), 256)
    blocks = NS(slot_mapping=NS(gpu=torch.zeros(1)), num_blocks_per_row=np.array([1]))
    batch = NS(
        req_ids=["r"],
        num_computed_tokens_cpu=np.array([0]),
        block_table=NS(block_tables=[blocks]),
    )
    provider.runner = NS(
        input_batch=batch,
        requests={"r": NS(block_ids=([1],))},
        _model_forward=lambda n: n,
    )
    provider.after_cache_bind()
    step = NS(num_scheduled_tokens={"r": 2})
    provider.before_execute_model(step)
    provider.after_attention_metadata(None, 2, 1)
    q, k = torch.ones(2, 4, 4), torch.ones(2, 2, 4)
    for i in range(2):
        y = method.forward(
            i,
            0.5,
            None,
            q,
            k,
            k,
            None,
            NS(causal=True, attn_mask=None),
            output=torch.empty_like(q),
        )
        torch.testing.assert_close(y, q)
    provider.after_execute_model(step, None)
    fields = json.loads(provider.profiler.path.read_text())
    assert fields["path"] == "reference" and fields["batch"] == "prefill_or_mixed"
    assert fields["host_ms"]["reference"] == sum(
        layer["host_ms"]["reference"] for layer in fields["layers"].values()
    )
    assert method.sample is None
    for _ in range(8):
        assert provider.profiler.slots.acquire(blocking=False)
    assert provider.profiler.begin("NONE", 1, 1, False) is None
    assert provider.profiler.counts["dropped"] == 1
