# SPDX-License-Identifier: Apache-2.0
"""Exact, row-dependent GQA. All positions here are post-RoPE semantics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import Window
from .pages import PageStore


def positions(window: Window | None, end: int, low: int, high: int) -> np.ndarray:
    if window is None:
        return np.arange(low, high, dtype=np.int64)
    return np.concatenate(
        [
            np.arange(max(low, a), min(high, b), dtype=np.int64)
            for a, b in window.ranges(end)
        ]
    )


@dataclass(frozen=True)
class Span:
    offset: int
    count: int
    begin: int
    blocks: np.ndarray

    @property
    def rows(self):
        return slice(self.offset, self.offset + self.count)


def _attend(q, k, v, begin, window, scale, mask):
    # k/v contain the union of this chunk's visible rows in semantic order.
    count, group, dim = q.shape
    if q.device.type == "npu" and (window is None or count == 1):
        import torch_npu

        causal = count > 1
        return torch_npu.npu_fused_infer_attention_score(
            query=q.contiguous(),
            key=k[:, None, :].contiguous(),
            value=v[:, None, :].contiguous(),
            input_layout="TND",
            num_heads=group,
            num_key_value_heads=1,
            scale=scale,
            actual_seq_lengths=[count],
            actual_seq_lengths_kv=[len(k)],
            sparse_mode=3 if causal else 0,
            atten_mask=mask if causal else None,
        )[0]

    # Tile Q to skip the gap between prefix and recent history. Within
    # each tile mask the two moving boundaries before a *single* softmax.
    result = torch.empty_like(q)
    prefix = 0 if window is None else window.prefix
    end = begin + count
    for row in range(0, count, 128):
        stop = min(row + 128, count)
        first, last = begin + row + 1, begin + stop
        start = 0 if window is None else window.start(first)
        sink = min(prefix, first)
        # The last (end-start) entries are contiguous in semantic time.
        left, right = len(k) - (end - start), len(k) - (end - last)
        kt = torch.cat((k[:sink], k[left:right]))
        vt = torch.cat((v[:sink], v[left:right]))
        scores = q[row:stop].reshape(-1, dim) @ kt.T
        scores = scores.view(stop - row, group, -1).float() * scale
        if count > 1:
            lengths = torch.arange(first, last + 1, device=q.device)[:, None]
            keys = torch.arange(start, last, device=q.device)[None, :]
            hidden = keys >= lengths
            if window is not None:
                starts = torch.tensor(
                    [window.start(i) for i in range(first, last + 1)], device=q.device
                )
                hidden = hidden | ((keys >= prefix) & (keys < starts[:, None]))
            scores[:, :, sink:].masked_fill_(hidden[:, None, :], -torch.inf)
        weights = scores.softmax(-1).to(v.dtype)
        result[row:stop] = (weights.reshape(-1, len(vt)) @ vt).view(-1, group, dim)
    return result


def forward_group(
    store: PageStore,
    head: int,
    span: Span,
    window: Window | None,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    begin = span.begin
    end = begin + span.count
    # Only read history visible to the first query. A later query cannot
    # recover an older position. Never crop current K/V before attention.
    history = positions(window, begin + 1, 0, begin)
    if len(history):
        old_k, old_v = store.read(span.blocks, head, history)
        keys = torch.cat((old_k, k))
        values = torch.cat((old_v, v))
    else:
        keys, values = k, v
    output = _attend(q, keys, values, begin, window, scale, mask)
    keep = positions(window, end, begin, end)
    store.write(span.blocks, head, keep, begin, k, v)
    return output
