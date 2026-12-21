# SPDX-License-Identifier: Apache-2.0
"""AoH owns the attention path. The host still owns requests and blocks."""

from __future__ import annotations

from functools import partial

import numpy as np

from ...runtime.provider import AscendKVCompressionProvider
from ...runtime.scheduler import SchedulerCompressionState
from ..base import KVCompressionMethod
from .attention import Span, forward_group
from .pages import PAGE, Allocation, Layout, PageStore, shard


class AoHScheduler(SchedulerCompressionState):
    def __init__(self, scheduler, backend):
        self.allocation = Allocation(
            backend.table(), backend.size, backend.config.window, backend.limit
        )
        super().__init__(scheduler, backend)

    def after_schedule(self, output):
        # All storage is allocated at admission/append. No copy transaction.
        pass


class AoHMethod(KVCompressionMethod):
    def __init__(self, backend):
        self.backend = backend
        self.window = backend.config.window
        self.paged = None
        self.sample = None
        self.capture_decode = False
        self.device_ready = False
        self.spans: list[Span] = []
        self.seen: set[int] = set()

    def compatibility_reasons(self, worker):
        reasons = []
        if getattr(worker, "sparse_kv_offload_enabled", False):
            reasons.append("AoH cannot share KV storage with sparse offload")
        if getattr(worker, "use_dcp", False):
            reasons.append("AoH does not support context parallelism")
        return tuple(reasons)

    def compress(self, request):
        raise RuntimeError("AoH cache writes must run inside attention")

    def bind_model_runner(self, runner, layer_caches):
        from vllm.distributed import get_tensor_model_parallel_rank

        rank = get_tensor_model_parallel_rank() if self.backend.size > 1 else 0
        self.rank = rank
        self.labels = shard(self.backend.labels, self.backend.size, rank)
        shape = self.backend.model_shape
        caches = tuple(sorted(layer_caches, key=lambda c: c.layer_index))
        if tuple(c.layer_index for c in caches) != shape.full_attention_layer_indices:
            raise RuntimeError("AoH cache layers do not match the classification")
        self.group = shape.num_attention_heads // shape.num_kv_heads
        self.layout = Layout.build(self.labels, self.window, self.backend.limit)
        self.caches = caches
        context = runner.compilation_config.static_forward_context
        for i, cache in enumerate(caches):
            layer = context[cache.name]
            impl = layer.impl
            if (
                not callable(getattr(impl, "forward", None))
                or impl.num_heads != self.group * self.labels.shape[1]
                or impl.num_kv_heads != self.labels.shape[1]
                or getattr(impl, "head_size", None) != shape.head_dim
                or any(
                    getattr(impl, attr, None) is not None
                    for attr in (
                        "sinks",
                        "sliding_window",
                        "alibi_slopes",
                        "kv_sharing_target_layer_name",
                    )
                )
                or not getattr(
                    layer.attn_backend, "forward_includes_kv_cache_update", False
                )
            ):
                raise RuntimeError(f"unsupported AoH attention backend: {cache.name}")
            impl.forward = partial(self.forward, i, impl.scale)

    def forward(
        self,
        index,
        scale,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
    ):
        if output is None or output_scale is not None or output_block_scale is not None:
            raise RuntimeError("AoH requires an unquantized output buffer")
        if self.paged is not None and self.capture_decode:
            return self.paged.forward(index, scale, query, key, value, output)
        if not self.spans and not self.device_ready:
            # Eager dummy/profile calls have no live request mapping.
            return output.zero_()
        if (
            index in self.seen
            or key is None
            or value is None
            or not getattr(attn_metadata, "causal", False)
            or query.dtype != self.caches[index].k_cache.dtype
            or key.dtype != query.dtype
            or value.dtype != query.dtype
        ):
            raise RuntimeError("invalid AoH causal attention step")
        self.seen.add(index)
        if self.paged is not None:
            return self.paged.forward(
                index, scale, query, key, value, output, attn_metadata.attn_mask
            )
        if self.sample is not None:
            mark = self.sample.start()
        width = self.labels.shape[1]
        for span in self.spans:
            rows = span.rows
            for local, global_head in enumerate(self.labels[index]):
                heads = slice(local * self.group, (local + 1) * self.group)
                output[rows, heads] = forward_group(
                    self.store,
                    index * width + local,
                    span,
                    None if global_head else self.window,
                    query[rows, heads],
                    key[rows, local],
                    value[rows, local],
                    scale,
                    attn_metadata.attn_mask,
                )
        last = self.spans[-1]
        output[last.offset + last.count :].zero_()
        if self.sample is not None:
            self.sample.stop(mark, "reference", index)
        return output


class AoHProvider(AscendKVCompressionProvider):
    def __init__(self, backend):
        super().__init__(backend)
        self.lengths: dict[str, int] = {}
        self.scheduled: dict[str, int] = {}
        self.next_lengths: dict[str, int] = {}
        self.profiler = None

    def after_model_load(self, runner):
        if self.backend.swaps:
            from .balance import exchange_shards

            exchange_shards(
                runner,
                self.model_shape.full_attention_layer_indices,
                self.backend.swaps,
            )

    def after_cache_bind(self):
        self.lengths.clear()
        self.method.paged = None
        if self.backend.config.profiling.enabled and self.profiler is None:
            from .profile import AoHProfiler

            self.profiler = AoHProfiler(self.method, self.runner)
        self.blocks = self.runner.input_batch.block_table.block_tables[
            self.attention_group_index
        ]
        # AoH owns all KV writes. Keep the unused host slots padded without
        # launching slot mapping or allocating dummy positions on every step.
        self.blocks.slot_mapping.gpu.fill_(-1)
        if self.backend.fast and self.method.caches[0].k_cache.device.type == "npu":
            from .device import PagedAttention

            self.method.paged = PagedAttention(
                self.method.caches,
                self.method.layout,
                self.method.labels,
                self.method.window,
                self.method.group,
                self.blocks.block_table.gpu,
                self.runner.max_num_reqs,
                self.runner.max_num_tokens,
            )
            return
        if self.backend.graph or self.backend.config.implementation == "triton":
            raise RuntimeError("AoH Triton execution requires NPU caches")
        self.method.store = PageStore(
            self.method.caches,
            self.method.layout,
            self.cache_blocks_per_scheduler_block,
        )

    def physical_positions_for_slot_mapping(self, positions):
        return None

    def before_execute_model(self, scheduler_output):
        self.scheduled = scheduler_output.num_scheduled_tokens
        self.method.capture_decode = False
        self.method.device_ready = False
        self.full_replay = False
        self.method.seen.clear()
        self.method.spans.clear()

    def discard_request(self, request_id):
        self.lengths.pop(request_id, None)
        super().discard_request(request_id)

    def before_update_states(self, output):
        for ids in (
            output.finished_req_ids,
            getattr(output, "preempted_req_ids", None),
            output.scheduled_cached_reqs.resumed_req_ids,
        ):
            for request_id in ids or ():
                self.discard_request(request_id)

    def after_update_states(self, output):
        for request_id in self.lengths.keys() - self.runner.requests.keys():
            self.discard_request(request_id)

    def after_attention_metadata(self, result, num_tokens, num_reqs):
        paged = self.method.paged
        full = getattr(self.attention_graph_mode, "name", None) == "FULL"
        self.method.capture_decode = False
        if not self.scheduled:
            if paged is not None:
                paged.dummy()
                self.method.capture_decode = full
            return result
        if full and (paged is None or num_reqs != num_tokens):
            raise RuntimeError("AoH FULL replay requires single-token decode")
        self.full_replay = full
        if self.profiler is None:
            return self._prepare(result, num_tokens, num_reqs)
        sample = self.profiler.begin(
            getattr(self.attention_graph_mode, "name", "NONE"),
            num_tokens,
            num_reqs,
            paged is not None,
        )
        if sample is None:
            return self._prepare(result, num_tokens, num_reqs)
        mark = sample.start()
        result = self._prepare(result, num_tokens, num_reqs)
        sample.stop(mark, "metadata")
        batch = self.runner.input_batch
        # Snapshot only CPU metadata. The runner may reorder rows before export.
        sample.batch = (
            np.array(batch.num_computed_tokens_cpu[:num_reqs], dtype=np.int64),
            np.fromiter(
                (self.scheduled[r] for r in batch.req_ids[:num_reqs]),
                np.int64,
                num_reqs,
            ),
            int(self.blocks.num_blocks_per_row[:num_reqs].sum()),
        )
        # FULL runs only have the outer model timer. Never capture profiler
        # events in a graph, even in the event of a first-use capture.
        if not full:
            if paged is not None:
                paged.sample = sample
            else:
                self.method.sample = sample
        return result

    def _prepare(self, result, num_tokens, num_reqs):
        paged = self.method.paged
        batch = self.runner.input_batch
        spans = []
        offset = 0
        ids = batch.req_ids[:num_reqs]
        if len(ids) != len(self.scheduled):
            raise RuntimeError("AoH metadata differs from scheduled batch")
        if paged is not None:
            if self.blocks.block_table.gpu is not paged.table:
                raise RuntimeError(
                    "AoH device block table replaced after graph binding"
                )
            if num_reqs == num_tokens and num_reqs <= 16:
                # Avoid constructing several arrays for a small decode batch.
                capacity = self.method.layout.capacity
                pages = self.blocks.num_blocks_per_row
                starts = batch.num_computed_tokens_cpu
                history = 0
                for i, rid in enumerate(ids):
                    begin = int(starts[i])
                    if self.scheduled[rid] != 1 or not 0 <= begin < self.backend.limit:
                        raise RuntimeError("invalid AoH device batch")
                    if begin and self.lengths.get(rid) != begin:
                        raise RuntimeError(
                            "AoH history missing or rewound without recompute"
                        )
                    if int(pages[i]) * PAGE < capacity[begin // PAGE + 1]:
                        raise RuntimeError("insufficient private blocks for AoH")
                    self.next_lengths[rid] = begin + 1
                    history = max(history, begin)
                paged.prepare_decode(self.runner.seq_lens, num_tokens, history)
                self.method.device_ready = True
                return result
            begins = np.asarray(
                batch.num_computed_tokens_cpu[:num_reqs], dtype=np.int64
            )
            counts = np.fromiter((self.scheduled[r] for r in ids), np.int64, num_reqs)
            ends = begins + counts
            expected = np.fromiter(
                (self.lengths.get(r, 0) for r in ids), np.int64, num_reqs
            )
            if np.any((begins != 0) & (begins != expected)):
                raise RuntimeError("AoH history missing or rewound without recompute")
            if (
                counts.sum() != num_tokens
                or np.any(counts <= 0)
                or np.any(ends > self.backend.limit)
            ):
                raise RuntimeError("invalid AoH device batch")
            need = self.method.layout.capacity[(ends + PAGE - 1) // PAGE]
            if np.any(self.blocks.num_blocks_per_row[:num_reqs] * PAGE < need):
                raise RuntimeError("insufficient private blocks for AoH")
            paged.prepare(self.runner.seq_lens, begins, counts, num_tokens)
            self.method.device_ready = True
            self.next_lengths = dict(zip(ids, ends.tolist(), strict=True))
            return result
        for i, request_id in enumerate(ids):
            count = self.scheduled[request_id]
            begin = int(batch.num_computed_tokens_cpu[i])
            if begin and self.lengths.get(request_id) != begin:
                raise RuntimeError("AoH history missing or rewound without recompute")
            end = begin + count
            if not 0 < count <= end <= self.backend.limit:
                raise RuntimeError("invalid AoH request length")
            need = self.method.layout.capacity[(end + PAGE - 1) // PAGE]
            request = self.runner.requests[request_id]
            blocks = np.asarray(
                request.block_ids[self.attention_group_index], dtype=np.int64
            )
            if len(blocks) * self.scheduler_block_size < need:
                raise RuntimeError("insufficient private blocks for AoH")
            if (
                blocks.ndim != 1
                or np.any(blocks < 0)
                or np.any(blocks >= self.method.store.block_count)
            ):
                raise RuntimeError("invalid private block ID for AoH")
            spans.append(Span(offset, count, begin, blocks))
            offset += count
        if len(spans) != len(self.scheduled) or offset != num_tokens:
            raise RuntimeError("AoH metadata differs from scheduled batch")
        self.next_lengths = {
            rid: s.begin + s.count for rid, s in zip(ids, spans, strict=True)
        }
        self.method.spans = spans
        return result

    def after_execute_model(self, output, result):
        if self.scheduled:
            # Python attention callbacks do not execute on a FULL replay.
            replay = self.full_replay and not self.method.seen
            if not replay and len(self.method.seen) != len(self.layer_caches):
                raise RuntimeError("AoH did not execute all full-attention layers")
            self.lengths.update(self.next_lengths)
            if self.profiler is not None:
                self._clear_sample()
                self.profiler.finish(replay)
        self.method.spans.clear()
        self.scheduled = {}
        self.next_lengths = {}
        self.method.device_ready = False
        return result

    def compress_scheduled_requests(self, output):
        pass

    def _clear_sample(self):
        self.method.sample = None
        if self.method.paged is not None:
            self.method.paged.sample = None

    def on_step_error(self, output):
        if self.profiler is not None:
            self._clear_sample()
            self.profiler.abort()
        for request_id in output.num_scheduled_tokens:
            self.discard_request(request_id)
        self.method.spans.clear()
        self.scheduled = {}
        self.next_lengths = {}
        self.method.device_ready = False
