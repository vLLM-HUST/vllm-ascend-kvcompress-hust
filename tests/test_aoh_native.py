# SPDX-License-Identifier: Apache-2.0
"""Check the input of each native attention call independently of device math."""

from fractions import Fraction

import numpy as np
import pytest
import torch

from vllm_ascend_kvcompress.methods.aoh.config import Window
from vllm_ascend_kvcompress.methods.aoh.native import PACK_TILE, plan_batch


@pytest.mark.parametrize(
    "window",
    [
        None,
        Window(),
        Window(0, 1, Fraction(0)),
        Window(7, 17, Fraction(1, 3)),
        Window(2, 3, Fraction(1)),
    ],
)
@pytest.mark.parametrize("skip", [0, 2])
def test_packed_rows_preserve_exact_visibility(window, skip):
    begins = [9000, 102, 0, 655, 511, 5100, 8031, 0]
    counts = [1, 1, 12, 1025, 7, 2110, 1, 33]
    plan = plan_batch(begins, counts, skip, window)
    plan.materialize("cpu", window, torch.arange(10000, dtype=torch.int32))
    # Encode the request ID as part of every position so mixing requests
    # cannot pass even if their visible ranges happen to be identical.
    incoming = np.concatenate(
        [
            row * 10000 + b + np.arange(n)
            for row, (b, n) in enumerate(zip(begins, counts, strict=True))
        ]
    )
    packed = np.full(plan.packed, -1)
    if plan.tiles is None:
        # A one-token window needs no historical gather even for late chunks.
        packed[:] = incoming[skip:]
    for row, src, dst, n in [] if plan.tiles is None else plan.tiles.tolist():
        assert 0 < n <= PACK_TILE
        assert (packed[dst : dst + n] == -1).all()
        if row >= 0:
            assert src // 128 == (src + n - 1) // 128
            assert src + n <= begins[row]
            packed[dst : dst + n] = row * 10000 + src + np.arange(n)
        else:
            packed[dst : dst + n] = incoming[src : src + n]
    assert (packed >= 0).all()
    current = skip
    for call in plan.calls:
        assert call.q.start == current
        current = call.q.stop
        q0 = k0 = 0
        for q1, k1 in zip(call.q_lengths, call.kv_lengths, strict=True):
            for i in range(q0, q1):
                row, position = divmod(int(incoming[call.q.start + i]), 10000)
                length = position + 1
                intervals = window.ranges(length) if window else [(0, length)]
                expected = (
                    np.concatenate([np.arange(a, b) for a, b in intervals])
                    + row * 10000
                )
                if call.mask is None:
                    visible = packed[call.kv][k0 : k1 - q1 + i + 1]
                else:
                    visible = packed[call.kv][~call.mask[i].numpy()]
                np.testing.assert_array_equal(visible, expected)
            q0, k0 = q1, k1
    assert current == sum(counts)


def test_first_chunk_reuses_projection_storage():
    plan = plan_batch([1234, 0, 0], [1, 22, 333], 1, Window())
    assert not plan.sources and len(plan.calls) == 1
    call = plan.calls[0]
    assert call.q == slice(1, 356) and call.kv == slice(0, 355)
    assert call.q_lengths == call.kv_lengths == [22, 355]


def test_windowed_first_chunk_avoids_repacking():
    plan = plan_batch([0], [2700], 0, Window())
    assert not plan.sources and len(plan.calls) == 1
    assert plan.calls[0].local == (0, 0)
    tiled = plan_batch([0], [4097], 0, Window())
    assert [c.q_lengths for c in tiled.calls] == [[2048], [2048], [1]]
    assert tiled.sources and tiled.calls[-1].kv_lengths == [512]
