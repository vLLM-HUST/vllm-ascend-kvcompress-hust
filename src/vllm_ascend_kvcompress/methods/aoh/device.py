# SPDX-License-Identifier: Apache-2.0
"""Batched AoH kernel launches. ACL replay reads only stable device buffers."""

from __future__ import annotations

import numpy as np
import torch

from . import kernels
from .native import PACK_TILE, plan_batch


def tile_metadata(begins, counts, tile):
    """Build one plan per mixed batch, independent of depth and KV length."""
    counts = np.asarray(counts, dtype=np.int32)
    bases = counts.cumsum(dtype=np.int32) - counts
    tiles = (counts + tile - 1) // tile
    rows = np.repeat(np.arange(len(counts), dtype=np.int32), tiles)
    starts = tiles.cumsum(dtype=np.int32) - tiles
    offsets = (np.arange(len(rows), dtype=np.int32) - starts[rows]) * tile
    return np.stack(
        (
            rows,
            bases[rows],
            counts[rows],
            np.asarray(begins, dtype=np.int32)[rows],
            offsets,
        ),
        axis=1,
    )


def partial_capacity(width):
    return 256 if width == 1 else 64


def decode_splits(jobs, width, history=None):
    # Bound workspace by the grid size. During graph capture, history varies
    # between replays, so choose a fixed plan without reading device lengths.
    splits = 1
    # One KV head per rank exposes very little batch parallelism, and
    # ragged prompts can leave a single long row on the critical path.
    target = 256 if width == 1 else 32
    limit = 8 if width == 1 and jobs > 1 else 16
    while jobs * width * splits < target and splits < limit:
        if 2 * jobs * splits > partial_capacity(width):
            break
        if history is not None and history <= splits * 64:
            break
        splits *= 2
    return splits


class PagedAttention:
    """One persistent workspace per runner, reused in model execution order."""

    def __init__(
        self, caches, layout, labels, window, group, table, max_reqs, max_tokens
    ):
        self.caches = caches
        self.table = table
        self.width = labels.shape[1]
        self.group = group
        self.dim = caches[0].k_cache.shape[-1]
        self.tile = 16
        device = table.device
        dtype = caches[0].k_cache.dtype
        if (
            table.ndim != 2
            or table.dtype != torch.int32
            or table.stride(1) != 1
            or table.shape[0] < max_reqs
            or any(
                x.device != device
                or x.dtype != dtype
                or x.shape[1:] != (128, self.width, self.dim)
                for c in caches
                for x in (c.k_cache, c.v_cache)
            )
        ):
            raise RuntimeError("invalid AoH device table or cache layout")
        self.banks = torch.tensor(
            [
                (
                    c.k_cache.data_ptr(),
                    c.v_cache.data_ptr(),
                    c.k_cache.stride(0),
                    c.v_cache.stride(0),
                )
                for c in caches
            ],
            device=device,
            dtype=torch.int64,
        )
        self.slots = torch.as_tensor(layout.slots, device=device, dtype=torch.int32)
        self.labels = torch.as_tensor(labels.copy(), device=device, dtype=torch.int32)
        self.common = dict(
            WIDTH=self.width,
            HEADS=labels.size,
            TABLE_STRIDE=table.stride(0),
            D=self.dim,
            PREFIX=window.prefix,
            FLOOR=window.minimum,
            NUM=window.ratio.numerator,
            DEN=window.ratio.denominator,
        )
        self.lengths = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self.tiles = torch.empty((max_tokens, 5), dtype=torch.int32, device=device)
        # Shared by all layers, including the padded capture buckets.
        self.parts = torch.empty(
            (partial_capacity(self.width), self.width, group * (self.dim + 8)),
            dtype=torch.float32,
            device=device,
        )
        self.head_types = labels.astype(bool).tolist()
        self.window = window
        self.native = device.type == "npu"
        self.plans = {}
        self.axis = None
        self.scratch = None
        self.leading = 0
        self.minimum = window.minimum
        self.decode = True
        self.num_tiles = 0
        self.tokens = 0
        self.live_rows = 0
        self.history = None
        self.sample = None

    def prepare_decode(self, seq_lens, tokens, history):
        self.plans.clear()
        self.decode = True
        self.tokens = tokens
        # Padded graph rows and capture runs may never write KV.
        self.lengths[:tokens].copy_(seq_lens[:tokens])
        if tokens < self.live_rows:
            self.lengths[tokens : self.live_rows].zero_()
        self.live_rows = tokens
        self.history = history

    def prepare(self, seq_lens, begins, counts, tokens):
        if tokens == len(counts):
            self.prepare_decode(seq_lens, tokens, int(np.max(begins)))
            return
        self.plans.clear()
        self.leading = 0
        if self.native:
            self._prepare_fia(seq_lens, begins, counts)
        self.decode = False
        self.tokens = tokens
        plan = tile_metadata(begins, counts, self.tile)[self.leading :]
        self.num_tiles = len(plan)
        self.tiles[: self.num_tiles].copy_(torch.from_numpy(plan), non_blocking=True)

    def _prepare_fia(self, seq_lens, begins, counts):
        # Ascend normally moves single-token requests to the front. Launch
        # the page-direct decode kernel for that prefix without reordering
        # requests or allocating a dense copy of their long histories.
        leading = int(np.argmax(np.asarray(counts) != 1))
        dense = plan_batch(begins, counts, leading, None)
        local = (
            dense
            if max(
                int(b) + int(c)
                for b, c in zip(begins[leading:], counts[leading:], strict=True)
            )
            <= self.minimum
            else plan_batch(begins, counts, leading, self.window)
        )
        plans = (dense,) if dense is local else (dense, local)
        need = max((p.packed for p in plans if p.sources), default=0)
        masks = sum(
            c.q_lengths[0] * c.kv_lengths[0] for c in local.calls if c.local is not None
        )
        # Bound temporary memory. Unusual huge batches retain the direct
        # paged implementation, with no change in the visible token sets.
        if need > 131072 or masks > 128 * 1024 * 1024:
            return
        if leading:
            # Reuse the split variants compiled for graph buckets on single
            # KV-head ranks. A new short-history variant can otherwise JIT
            # on the first mixed batch while the entire queue waits.
            history = None if self.width == 1 else int(np.max(begins[:leading]))
            self.prepare_decode(seq_lens, leading, history)
        self.leading = leading
        if self.axis is None:
            self.axis = torch.arange(
                self.slots.shape[0] * 128, device=self.table.device, dtype=torch.int32
            )
            self.causal = torch.ones(
                (2048, 2048), dtype=torch.bool, device=self.table.device
            ).triu_(1)
        if need and (self.scratch is None or self.scratch.shape[1] < need):
            self.scratch = self.caches[0].k_cache.new_empty(
                (2, 1 << (need - 1).bit_length(), 1, self.dim)
            )
        for plan in plans:
            plan.materialize(self.table.device, self.window, self.axis)
        self.plans = {True: dense, False: local}

    def dummy(self):
        self.decode = True
        self.lengths.zero_()
        self.live_rows = 0
        self.history = None
        self.sample = None

    def forward(self, index, scale, q, k, v, out, mask=None):
        if (
            q.dtype != self.caches[0].k_cache.dtype
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            or q.ndim != 3
            or q.shape[1:] != (self.width * self.group, self.dim)
            or k.shape != v.shape
            or k.shape[1:] != (self.width, self.dim)
            or out.shape != q.shape
            or out.dtype != q.dtype
            or any(x.stride(-1) != 1 or x.stride(1) != self.dim for x in (q, k, v, out))
        ):
            raise RuntimeError("unexpected AoH QKV strides or shape")
        if self.decode:
            self._attention(index, scale, q, k, v, out, True)
            return out
        sample = self.sample
        if self.plans:
            if self.leading:
                n = self.leading
                self._attention(index, scale, q[:n], k[:n], v[:n], out[:n], True)
            self._fia(index, scale, q, k, v, out)
        else:
            self._attention(index, scale, q, k, v, out, False)
        # Commit only after all prefill queries have finished reading pages.
        if sample is not None:
            mark = sample.start()
        kernels._append[(self.num_tiles, self.width)](
            k,
            v,
            self.tiles,
            self.table,
            self.slots,
            self.banks,
            self.labels,
            index,
            TILE=self.tile,
            SK=k.stride(0),
            SV=v.stride(0),
            **self.common,
        )
        if len(out) > self.tokens:
            out[self.tokens :].zero_()
        if sample is not None:
            sample.stop(mark, "append", index)
        return out

    def _fia(self, index, scale, q, k, v, out):
        import torch_npu

        sample = self.sample
        for col, full in enumerate(self.head_types[index]):
            plan = self.plans[full]
            heads = slice(col * self.group, (col + 1) * self.group)
            if plan.tiles is None:
                pk = k[self.leading : self.tokens, col : col + 1]
                pv = v[self.leading : self.tokens, col : col + 1]
            else:
                if sample is not None:
                    mark = sample.start()
                pk, pv = self.scratch.unbind()
                kernels._pack[(len(plan.tiles),)](
                    k,
                    v,
                    pk,
                    pv,
                    plan.tiles,
                    self.table,
                    self.slots,
                    self.banks,
                    index,
                    col,
                    SK=k.stride(0),
                    SV=v.stride(0),
                    WIDTH=self.width,
                    HEADS=self.common["HEADS"],
                    TABLE_STRIDE=self.table.stride(0),
                    D=self.dim,
                    TILE=PACK_TILE,
                )
                if sample is not None:
                    sample.stop(mark, "pack", index)
            for call in plan.calls:
                if sample is not None:
                    mark = sample.start()
                query = q[call.q, heads].contiguous()
                key = pk[call.kv].contiguous()
                value = pv[call.kv].contiguous()
                if call.mask is None:
                    y, _ = torch_npu.npu_fused_infer_attention_score(
                        query,
                        key,
                        value,
                        input_layout="TND",
                        num_heads=self.group,
                        num_key_value_heads=1,
                        scale=scale,
                        actual_seq_lengths=call.q_lengths,
                        actual_seq_lengths_kv=call.kv_lengths,
                        sparse_mode=3,
                        atten_mask=self.causal,
                    )
                else:
                    y, _ = torch_npu.npu_fused_infer_attention_score(
                        query[None],
                        key[None],
                        value[None],
                        input_layout="BSND",
                        num_heads=self.group,
                        num_key_value_heads=1,
                        scale=scale,
                        sparse_mode=1,
                        atten_mask=call.mask,
                    )
                    y = y[0]
                out[call.q, heads].copy_(y)
                if sample is not None:
                    sample.stop(
                        mark, "fia_window" if call.mask is not None else "fia", index
                    )

    def _attention(self, index, scale, q, k, v, out, decode):
        jobs = len(q) if decode else self.num_tiles
        if decode and jobs > len(self.lengths):
            raise RuntimeError("AoH graph batch exceeds request capacity")
        splits = decode_splits(jobs, self.width, self.history) if decode else 1
        sample = self.sample
        if sample is not None:
            sample.fields["splits"] = splits
            if not self.decode and decode:
                sample.fields["mixed_decode_rows"] = jobs
            mark = sample.start()
        meta = self.lengths if decode else self.tiles
        args = (meta, self.table, self.slots, self.banks, self.labels)
        kw = dict(self.common, SK=k.stride(0), SV=v.stride(0))
        kernels._attention[
            (jobs * splits, self.width if decode else self.width * self.group, 1)
        ](
            q,
            k,
            v,
            out,
            *args,
            self.parts,
            index,
            **kw,
            SQ=q.stride(0),
            SO=out.stride(0),
            SCALE=scale,
            G=self.group,
            DECODE=decode,
            SPLITS=splits,
            M=self.group if decode else self.tile,
            N=64 if decode else 32,
        )
        if sample is not None:
            sample.stop(mark, "decode_with_append" if decode else "prefill", index)
        if splits > 1:
            if sample is not None:
                mark = sample.start()
            kernels._merge[(jobs, self.width * self.group)](
                self.parts, out, out.stride(0), self.width, self.group, self.dim, splits
            )
            if sample is not None:
                sample.stop(mark, "merge", index)
