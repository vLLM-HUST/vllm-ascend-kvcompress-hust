# SPDX-License-Identifier: Apache-2.0
"""Pack head pages inside the request's full-attention blocks only."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from ...core.constants import KERNEL_CACHE_BLOCK_SIZE as PAGE
from ..base import LayerCache
from .config import Window


def shard(labels: np.ndarray, size: int, rank: int) -> np.ndarray:
    if size <= 0 or not 0 <= rank < size or labels.shape[1] % size:
        raise ValueError("invalid AoH tensor parallel partition")
    width = labels.shape[1] // size
    return labels[:, rank * width : (rank + 1) * width]


@dataclass(frozen=True)
class Layout:
    # [semantic page, flattened layer/KV head] -> request-relative head page.
    slots: np.ndarray
    capacity: np.ndarray

    @classmethod
    def build(cls, labels: np.ndarray, window: Window, limit: int) -> Layout:
        heads = labels.size
        global_ids = np.flatnonzero(labels)
        local_ids = np.flatnonzero(labels == 0)
        pages = (limit + PAGE - 1) // PAGE
        slots = np.empty((pages, heads), dtype=np.int64)
        capacity = np.zeros(pages + 1, dtype=np.int64)
        queue: deque[int] = deque()
        used = 0
        # Allocate on the first query of each page. Only reuse an expired
        # local page for the SAME head, so a chunk can read old K/V before
        # committing its own writes, regardless of layer execution order.
        for page in range(pages):
            row = slots[page]
            row[global_ids] = np.arange(used, used + len(global_ids))
            used += len(global_ids)
            start = window.start(page * PAGE + 1)
            if queue and (queue[0] + 1) * PAGE <= start:
                row[local_ids] = slots[queue.popleft(), local_ids]
            else:
                row[local_ids] = np.arange(used, used + len(local_ids))
                used += len(local_ids)
            if page * PAGE >= window.prefix:
                queue.append(page)
            capacity[page + 1] = ((used + heads - 1) // heads) * PAGE
        return cls(slots, capacity)


class Allocation:
    """The host assigns identical block IDs to all TP ranks."""

    def __init__(self, labels: np.ndarray, size: int, window: Window, limit: int):
        worst = max((shard(labels, size, r) for r in range(size)), key=np.sum)
        self.capacity = Layout.build(worst, window, limit).capacity

    def physical_tokens(self, tokens: int) -> int:
        if tokens < 0:
            raise ValueError("negative AoH allocation length")
        return min(tokens, int(self.capacity[(tokens + PAGE - 1) // PAGE]))


class PageStore:
    """Resolve the same logical layout against each request's private blocks.

    The host allocates one page per layer and KV head at every block offset.
    Treat these as independent storage, including on TP ranks with a single
    KV head per layer. Never flatten across a padded page stride.
    """

    def __init__(self, caches: tuple[LayerCache, ...], layout: Layout, factor: int):
        self.caches = caches
        self.layout = layout
        self.factor = factor
        self.width = caches[0].k_cache.shape[2]
        self.device = caches[0].k_cache.device
        self.contiguous = all(
            t.is_contiguous() for c in caches for t in (c.k_cache, c.v_cache)
        )
        self.block_count = (
            min(t.shape[0] for c in caches for t in (c.k_cache, c.v_cache)) // factor
        )

    def _indices(
        self,
        blocks: np.ndarray,
        head: int,
        positions: np.ndarray,
        begin: int | None = None,
    ):
        slots = self.layout.slots[positions // PAGE, head]
        relative, bank = np.divmod(slots, self.layout.slots.shape[1])
        pages = blocks[relative // self.factor] * self.factor + relative % self.factor
        layers, columns = np.divmod(bank, self.width)
        # Group by backing tensor on CPU and transfer the packed indices once.
        # Read destinations are compact. Write sources index the original chunk.
        order = np.argsort(layers, kind="stable")
        rows = order if begin is None else positions[order] - begin
        if self.contiguous:
            flat = (pages * PAGE + positions % PAGE) * self.width + columns
            indices = np.stack((rows, flat[order]))
        else:
            indices = np.stack(
                (rows, pages[order], positions[order] % PAGE, columns[order])
            )
        packed = torch.as_tensor(indices, device=self.device, dtype=torch.long)
        offset = 0
        for index, count in enumerate(np.bincount(layers)):
            if count:
                rows, *address = packed[:, offset : offset + count].unbind()
                yield self.caches[index], rows, tuple(address)
                offset += count

    def _view(self, tensor: torch.Tensor):
        if self.contiguous:
            return tensor.view(-1, tensor.shape[-1])
        return tensor

    def read(self, blocks: np.ndarray, head: int, positions: np.ndarray):
        cache = self.caches[0].k_cache
        k = cache.new_empty((len(positions), cache.shape[-1]))
        v = torch.empty_like(k)
        for layer, rows, address in self._indices(blocks, head, positions):
            k.index_copy_(0, rows, self._view(layer.k_cache)[address])
            v.index_copy_(0, rows, self._view(layer.v_cache)[address])
        return k, v

    def write(
        self,
        blocks: np.ndarray,
        head: int,
        positions: np.ndarray,
        begin: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ):
        for layer, source, address in self._indices(blocks, head, positions, begin):
            self._view(layer.k_cache)[address] = key.index_select(0, source)
            self._view(layer.v_cache)[address] = value.index_select(0, source)
