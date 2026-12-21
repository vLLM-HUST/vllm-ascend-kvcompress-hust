# SPDX-License-Identifier: Apache-2.0
"""Run with TRITON_INTERPRET=1 in the pinned Triton-Ascend environment."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_ascend_kvcompress.methods.aoh.config import Window
from vllm_ascend_kvcompress.methods.aoh.pages import Layout, PageStore
from vllm_ascend_kvcompress.methods.base import LayerCache


def _fia_reference(
    q,
    k,
    v,
    *,
    input_layout,
    num_heads,
    num_key_value_heads,
    scale,
    atten_mask,
    sparse_mode,
    actual_seq_lengths=None,
    actual_seq_lengths_kv=None,
):
    assert num_heads == q.shape[-2] and num_key_value_heads == 1

    def attend(q, k, v, mask):
        scores = (q.float() @ k[:, 0].float().T) * scale
        return (
            scores.masked_fill(mask[:, None, :], -torch.inf).softmax(-1)
            @ v[:, 0].float()
        ).to(q.dtype)

    if input_layout == "BSND":
        assert sparse_mode == 1
        return attend(q[0], k[0], v[0], atten_mask)[None], None
    assert input_layout == "TND" and sparse_mode == 3
    outputs = []
    a = b = 0
    for x, y in zip(actual_seq_lengths, actual_seq_lengths_kv, strict=True):
        mask = torch.ones(x - a, y - b, dtype=torch.bool).triu(y - b - x + a + 1)
        outputs.append(attend(q[a:x], k[b:y], v[b:y], mask))
        a, b = x, y
    return torch.cat(outputs), None


@pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1", reason="Triton CPU interpreter required"
)
@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("native", [False, True])
def test_page_direct_attention(width, native, monkeypatch):
    from vllm_ascend_kvcompress.methods.aoh.device import PagedAttention
    from vllm_ascend_kvcompress.methods.aoh.profile import Sample

    gen = torch.Generator().manual_seed(923)
    window = Window(9, 25)
    labels = np.array([[0, 1], [1, 0]])[:, :width]
    layout = Layout.build(labels, window, 1024)
    dim = 32
    group = 8

    def plane():
        return torch.full((20, 130, width, dim), torch.nan, dtype=torch.float16)[
            :, :128
        ]

    caches = tuple(LayerCache(str(i), i, plane(), plane()) for i in range(2))
    table = torch.tensor(
        [[7, 4, 6, 1, 2, 5, 3, 8], [17, 14, 16, 11, 12, 15, 13, 18]], dtype=torch.int32
    )
    table = torch.cat((table, table.new_zeros(30, table.shape[1])))
    device = PagedAttention(caches, layout, labels, window, group, table, 32, 1024)

    if native:
        device.native = True
        monkeypatch.setitem(
            sys.modules,
            "torch_npu",
            SimpleNamespace(npu_fused_infer_attention_score=_fia_reference),
        )

    def rand(heads):
        return torch.randn(2, 2, 1024, heads, dim, generator=gen, dtype=torch.float16)

    # Mimic V as a strided slice of the host's merged QKV projection.
    queries, keys, values = (
        rand(width * group),
        rand(width),
        rand(width * 3)[:, :, :, -width:],
    )
    device.parts.fill_(torch.nan)
    sample = Sample({}, None)
    device.sample = sample
    # Seed the first request just before a page boundary. A new request
    # joins it, then both switch to split decode and padded decode.
    begins = [249, 0]
    store = PageStore(caches, layout, 1)
    local = np.concatenate([np.arange(a, b) for a, b in window.ranges(begins[0])])
    for i in range(2):
        for h, full in enumerate(labels[i]):
            store.write(
                table[0].numpy(),
                i * width + h,
                np.arange(begins[0]) if full else local,
                0,
                keys[i, 0, :, h],
                values[i, 0, :, h],
            )
    for step, counts in enumerate(
        [[5, 17], [1, 35] if native else [35, 1], [1, 1], [1, 1]]
    ):
        ends = [a + b for a, b in zip(begins, counts, strict=True)]
        device.prepare(torch.tensor(ends), begins, counts, sum(counts))
        for i in range(2):

            def batch(tensor, i=i, begins=begins, ends=ends):
                return torch.cat(
                    [
                        tensor[i, r, b:e]
                        for r, (b, e) in enumerate(zip(begins, ends, strict=True))
                    ]
                )

            q, k, v = map(batch, (queries, keys, values))
            if step == 3:
                q, k, v = (
                    torch.cat((x, x.new_zeros(30, *x.shape[1:]))) for x in (q, k, v)
                )
            v = torch.cat((k, v), dim=1)[:, width:]
            out = torch.empty_like(q)
            device.forward(i, dim**-0.5, q, k, v, out)
            if step == 3:
                assert torch.count_nonzero(out[2:]) == 0
                for c in caches:
                    assert c.k_cache[0].isnan().all() and c.v_cache[0].isnan().all()
            offset = 0
            for r, (b, e) in enumerate(zip(begins, ends, strict=True)):
                rows = torch.arange(b + 1, e + 1)[:, None]
                cols = torch.arange(e)[None, :]
                for h, label in enumerate(labels[i]):
                    heads = slice(h * group, (h + 1) * group)
                    mask = cols < rows
                    if not label:
                        mask &= (cols < 9) | (
                            cols >= rows - ((rows + 9) // 10).clamp_min(25) + 9
                        )
                    scores = (
                        queries[i, r, b:e, heads].float() @ keys[i, r, :e, h].float().T
                    )
                    weights = (
                        (scores * dim**-0.5)
                        .masked_fill(~mask[:, None, :], -torch.inf)
                        .softmax(-1)
                    )
                    ref = weights @ values[i, r, :e, h].float()
                    torch.testing.assert_close(
                        out[offset : offset + e - b, heads].float(),
                        ref,
                        atol=0.003,
                        rtol=0.003,
                    )
                offset += e - b
        begins = ends
    fields = sample.resolve((0, 1))
    if native:
        assert fields["mixed_decode_rows"] == 1
    expected = {"fia", "fia_window", "pack"} if native else {"prefill"}
    assert set(fields["host_ms"]) == expected | {
        "append",
        "decode_with_append",
        "merge",
    }
    # The two schedules leave 256 and 290 tokens of history respectively.
    expected_splits = 4 if native else 8
    assert fields["splits"] == (expected_splits if width == 1 else 1)

    # A first token under a captured plan has no history. The first split
    # writes exactly once. All other partial output vectors are stale.
    device.parts.fill_(torch.nan)
    device.dummy()
    device.lengths[0] = 1
    q, k, v = (x[0, 0, :1] for x in (queries, keys, values))
    out = torch.empty_like(q)
    device.forward(0, dim**-0.5, q, k, v, out)
    torch.testing.assert_close(out, v.repeat_interleave(group, dim=1))
    for h in range(width):
        saved_k, saved_v = store.read(table[0].numpy(), h, np.array([0]))
        torch.testing.assert_close(saved_k, k[:, h])
        torch.testing.assert_close(saved_v, v[:, h])
