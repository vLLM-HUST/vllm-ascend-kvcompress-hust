# SPDX-License-Identifier: Apache-2.0
"""Opt-in AoH step telemetry. Keep events outside captured graphs."""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter

import numpy as np
import torch

from .pages import PAGE

logger = logging.getLogger("vllm.ascend_kvcompress.aoh")


def work_stats(
    labels, rank, size, window, begins, counts, pages, pair_bytes, layer_ids, detail
):
    """Logical KV vectors per query before GQA expansion, not HBM transactions."""
    width = labels.shape[1] // size
    full = labels.reshape(len(labels), size, width).sum(axis=2, dtype=np.int64)
    ends = begins + counts
    # Vectorize over scheduled tokens only, never over the cached history.
    if np.all(counts == 1):
        lengths = ends
    else:
        offsets = counts.cumsum() - counts
        lengths = np.repeat(begins - offsets, counts) + np.arange(1, counts.sum() + 1)
    n, d = window.ratio.as_integer_ratio()

    def budget(x):
        return np.minimum(x, np.maximum(window.minimum, (x * n + d - 1) // d))

    local = budget(ends)
    # The prefix and tail never overlap. Take their intersection with this chunk.
    kept = np.maximum(0, np.minimum(ends, window.prefix) - begins) + np.minimum(
        counts, np.maximum(0, local - window.prefix)
    )

    def by_layer(global_rows, local_rows):
        return full * global_rows + (width - full) * local_rows

    work = by_layer(lengths.sum(), budget(lengths).sum())
    live = by_layer(ends.sum(), local.sum())
    writes = by_layer(counts.sum(), kept.sum())
    peak = int(work.max(axis=1).sum())
    useful = int(live[:, rank].sum()) * pair_bytes
    allocated = int(pages) * PAGE * width * len(labels) * pair_bytes
    fields = dict(
        max_context=int(ends.max()),
        global_heads=int(full[:, rank].sum()),
        logical_kv_bytes=int(work[:, rank].sum()) * pair_bytes,
        dense_kv_bytes=int(lengths.sum()) * width * len(labels) * pair_bytes,
        kv_write_bytes=int(writes[:, rank].sum()) * pair_bytes,
        live_kv_bytes=useful,
        allocated_kv_bytes=allocated,
        unused_kv_bytes=allocated - useful,
        tp_kv_pairs=work.sum(axis=0).tolist(),
        tp_layer_imbalance=1.0 - int(work.sum()) / (size * peak),
    )
    if detail:
        fields["layers"] = {
            str(layer): dict(
                global_heads=int(full[i, rank]),
                tp_kv_pairs=work[i].tolist(),
                logical_kv_bytes=int(work[i, rank]) * pair_bytes,
                kv_write_bytes=int(writes[i, rank]) * pair_bytes,
                live_kv_bytes=int(live[i, rank]) * pair_bytes,
            )
            for i, layer in enumerate(layer_ids)
        }
    return fields


def split_stats(begins, padded, splits, window, heads, global_heads, group, dim):
    """Count decode programs with no work using the kernel's 64-row grid."""
    tiles = (begins + 63) // 64
    prefix = (np.minimum(begins, window.prefix) + 63) // 64
    n, d = window.ratio.as_integer_ratio()
    length = begins + 1
    start = window.prefix + np.maximum(
        0, length - np.maximum(window.minimum, (length * n + d - 1) // d)
    )
    local = tiles - np.maximum(0, np.minimum(length, start) // 64 - prefix)
    # With fewer tiles than splits, split zero has just the new token.
    busy = int(np.minimum(splits, tiles + 1).sum()) * global_heads
    busy += int(np.minimum(splits, local + 1).sum()) * (heads - global_heads)
    programs = padded * heads * splits
    return dict(
        splits=splits,
        idle_split_fraction=1 - busy / programs,
        partial_io_bytes=0 if splits == 1 else programs * group * (dim + 2) * 4 * 2,
    )


class Sample:
    """One sampled step. Nested timings (e.g. forward and attention) are inclusive."""

    def __init__(self, fields, event_factory):
        self.fields = fields
        self.event_factory = event_factory
        self.intervals = []

    def event(self):
        if self.event_factory is None:
            return None
        event = self.event_factory(enable_timing=True)
        event.record()
        return event

    def start(self):
        return self.event(), perf_counter()

    def stop(self, mark, stage, index=None):
        start, cpu = mark
        elapsed = (perf_counter() - cpu) * 1000
        self.intervals.append((stage, index, elapsed, start, self.event()))

    def resolve(self, layer_ids):
        if self.intervals and self.event_factory is not None:
            # One tail wait, normally on the logging thread. All markers are
            # on the runner's current stream, including the outer forward.
            self.intervals[-1][-1].synchronize()
        layers = self.fields.get("layers", {})
        for name, index, cpu, start, end in self.intervals:
            targets = [self.fields]
            if index is not None and layers:
                targets.append(layers[str(layer_ids[index])])
            device_ms = start.elapsed_time(end) if end is not None else None
            for target in targets:
                target.setdefault("host_ms", Counter())[name] += cpu
                if device_ms is not None:
                    target.setdefault("npu_ms", Counter())[name] += device_ms
        return self.fields


class AoHProfiler:
    """One per worker. A bounded backlog drops samples instead of delaying inference."""

    def __init__(self, method, runner):
        self.options = method.backend.config.profiling
        self.rank = method.rank
        self.size = method.backend.size
        self.labels = method.backend.labels
        self.window = method.window
        self.layer_ids = tuple(c.layer_index for c in method.caches)
        cache = method.caches[0].k_cache
        self.group = method.group
        self.dim = cache.shape[-1]
        self.pair_bytes = 2 * cache.shape[-1] * cache.element_size()
        self.device = cache.device
        self.event_factory = torch.npu.Event if cache.device.type == "npu" else None
        self.counts = Counter()
        self.sample = None
        self.pool = (
            None
            if self.options.sync
            else ThreadPoolExecutor(max_workers=1, thread_name_prefix="aoh-profile")
        )
        self.slots = BoundedSemaphore(8)
        self.path = None
        if self.options.sink:
            self.path = (
                Path(self.options.sink).expanduser()
                / f"aoh_rank{self.rank}_{os.getpid()}.jsonl"
            )
        original = runner._model_forward

        @wraps(original)
        def forward(num_tokens_padded, *args, **kwargs):
            sample = self.sample
            if sample is None:
                return original(num_tokens_padded, *args, **kwargs)
            sample.fields["padded_tokens"] = int(num_tokens_padded)
            mark = sample.start()
            result = original(num_tokens_padded, *args, **kwargs)
            sample.stop(mark, "model_forward")
            return result

        runner._model_forward = forward

    def begin(self, mode, tokens, rows, paged):
        self.counts["steps"] += 1
        decode = tokens == rows
        if decode:
            self.counts["decode"] += 1
            self.counts[f"decode_{mode.lower()}"] += 1
        if (self.counts["steps"] - 1) % self.options.every:
            return None
        if not self.slots.acquire(blocking=False):
            self.counts["dropped"] += 1
            return None
        self.sample = Sample(
            dict(
                step=self.counts["steps"],
                rank=self.rank,
                pid=os.getpid(),
                mode=mode,
                path="triton" if paged else "reference",
                batch="decode" if decode else "prefill_or_mixed",
                tokens=int(tokens),
                requests=int(rows),
            ),
            self.event_factory,
        )
        return self.sample

    def abort(self):
        if self.sample is not None:
            self.sample = None
            self.slots.release()

    def finish(self, replay):
        if replay:
            self.counts["full_replay"] += 1
        sample, self.sample = self.sample, None
        if sample is None:
            return
        sample.fields.update(
            full_replay=replay,
            totals=dict(self.counts),
            decode_replay_fraction=self.counts["full_replay"]
            / max(1, self.counts["decode"]),
        )
        if self.pool is None:
            self._emit(sample)
        else:
            self.pool.submit(self._emit, sample)

    def _emit(self, sample):
        try:
            if self.device.type == "npu" and self.pool is not None:
                torch.npu.set_device(self.device)
            sample.fields.update(
                work_stats(
                    self.labels,
                    self.rank,
                    self.size,
                    self.window,
                    *sample.batch,
                    self.pair_bytes,
                    self.layer_ids,
                    self.options.detail,
                )
            )
            fields = sample.fields
            if (
                fields["batch"] == "decode"
                and fields["path"] == "triton"
                and "padded_tokens" in fields
            ):
                from .device import decode_splits

                padded = fields["padded_tokens"]
                width = self.labels.shape[1] // self.size
                splits = fields.get("splits") or decode_splits(padded, width)
                fields.update(
                    split_stats(
                        sample.batch[0],
                        padded,
                        splits,
                        self.window,
                        self.labels.size // self.size,
                        fields["global_heads"],
                        self.group,
                        self.dim,
                    )
                )
            fields = sample.resolve(self.layer_ids)
            line = json.dumps(fields, separators=(",", ":"))
            logger.info("AOH_PROFILE %s", line)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except Exception:
            logger.warning("AoH profile sample could not be exported", exc_info=True)
        finally:
            self.slots.release()
