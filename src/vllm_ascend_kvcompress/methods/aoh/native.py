# SPDX-License-Identifier: Apache-2.0
"""Plan compact KV inputs for Ascend fused infer attention once per batch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import Window

# Bound a local mask by query rows times (visible history + query rows).
QUERY_TILE = 2048
DIRECT_LIMIT = 3072
PACK_TILE = 16


@dataclass
class Call:
    q: slice
    kv: slice
    q_lengths: list[int]
    kv_lengths: list[int]
    # A custom mask needs the semantic start and the removed middle length.
    local: tuple[int, int] | None = None
    mask: torch.Tensor | None = None


@dataclass
class Plan:
    calls: list[Call]
    sources: list[tuple[int, int, int, int]]
    packed: int
    tiles: torch.Tensor | None = None

    def materialize(self, device, window, axis):
        # Copy just the compact plan. It is reused by every matching layer.
        if self.sources:
            self.tiles = torch.from_numpy(pack_tiles(self.sources)).to(
                device, non_blocking=True
            )
        for call in self.calls:
            if call.local is not None:
                call.mask = window_mask(call, window, axis)


def plan_batch(begins, counts, skip, window: Window | None):
    """Each BSND call uses the union of all visible positions in its tile.
    Dense rows share a right-aligned causal TND call, including chunked rows.
    """
    calls = []
    sources = []
    base = skip
    packed = 0
    for row in range(skip, len(counts)):
        begin, count = int(begins[row]), int(counts[row])
        local = window is not None and window.budget(begin + count) < begin + count
        # Keep a medium first chunk in one FIA call so that an isolated
        # request can use its input projections without a packing pass.
        direct = begin == 0 and count <= DIRECT_LIMIT
        step = QUERY_TILE if local and not direct else count
        for offset in range(0, count, step):
            m = min(step, count - offset)
            first = begin + offset
            end = first + m
            prefix = window.prefix if local else 0
            gap = max(0, window.start(first + 1) - prefix) if local else 0
            start = packed
            # Split each span at the cache/input boundary. Later tiles can
            # read earlier rows of this chunk directly before page recycling.
            spans = ((0, prefix), (prefix + gap, end)) if gap else ((0, end),)
            for left, right in spans:
                if left < min(begin, right):
                    length = min(begin, right) - left
                    sources.append((row, left, packed, length))
                    packed += length
                if right > max(begin, left):
                    src = max(begin, left)
                    sources.append((-1, base + src - begin, packed, right - src))
                    packed += right - src
            n = packed - start
            q0 = base + offset
            custom = local and m > 1 and window.budget(end) < end
            if not custom and calls and calls[-1].local is None:
                prev = calls[-1]
                prev.q = slice(prev.q.start, q0 + m)
                prev.kv = slice(prev.kv.start, packed)
                prev.q_lengths.append(prev.q_lengths[-1] + m)
                prev.kv_lengths.append(prev.kv_lengths[-1] + n)
            else:
                calls.append(
                    Call(
                        slice(q0, q0 + m),
                        slice(start, packed),
                        [m],
                        [n],
                        (first, gap) if custom else None,
                    )
                )
        base += count
    if all(row == -1 and src == dst + skip for row, src, dst, _ in sources):
        sources = []
    return Plan(calls, sources, packed)


def pack_tiles(sources):
    """Split on semantic tile boundaries, so a gather never straddles a page."""
    rows, src, dst, lengths = np.asarray(sources, dtype=np.int32).T
    stops = src + lengths
    tiles = (stops - 1) // PACK_TILE - src // PACK_TILE + 1
    ids = np.repeat(np.arange(len(rows), dtype=np.int32), tiles)
    offset = (
        np.arange(len(ids), dtype=np.int32)
        - (tiles.cumsum(dtype=np.int32) - tiles)[ids]
    )
    aligned = (src[ids] // PACK_TILE + offset) * PACK_TILE
    lo = np.maximum(src[ids], aligned)
    size = np.minimum(stops[ids], aligned + PACK_TILE) - lo
    return np.stack((rows[ids], lo, dst[ids] + lo - src[ids], size), axis=1)


def window_mask(call, window, axis):
    first, gap = call.local
    # Compute the exact integer boundary on CPU once per query row, without
    # copying an M x N mask or using floating-point division for ceil().
    lengths = np.arange(first + 1, first + 1 + call.q_lengths[0], dtype=np.int64)
    n, d = window.ratio.as_integer_ratio()
    budget = np.maximum(window.minimum, (lengths * n + d - 1) // d)
    left = np.maximum(0, lengths - budget) + window.prefix - gap
    bounds = np.stack((left, lengths - gap)).astype(np.int32)
    lo, hi = torch.from_numpy(bounds).to(axis.device, non_blocking=True).unbind(0)
    cols = axis[: call.kv_lengths[0]][None, :]
    return (cols >= hi[:, None]) | ((cols >= window.prefix) & (cols < lo[:, None]))
