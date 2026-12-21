# Compression method architecture

English | [简体中文](methods.zh.md) | [Documentation](../README.md)

The plugin uses `vllm.general_plugins` for discovery and adapts internal HUST scheduler and worker interfaces. [Configuration](../usage/configuration.md) selects a backend. The two built-ins share host validation, but manage KV at different points in a model step.

## Runtime responsibilities

| Component | Responsibility |
| --- | --- |
| `core` and `host` | Check activation, read configuration, describe the model, connect host hooks and validate supported layouts |
| `CompressionBackend` | Parse method options, declare `runtime_spec` and select scheduler and provider factories in each process |
| Scheduler | Own request state, block allocation and release. The default implementation also authorizes and commits transactions |
| Provider | Bind worker caches, translate coordinates and manage worker state across host steps |
| `KVCompressionMethod` | Check method compatibility, bind the model runner and implement the worker algorithm |

The backend is constructed independently in each process. The scheduler can read the static budget without creating the worker algorithm or allocating accelerator buffers. The worker calls `prepare_model_load` before the host loads weights. The provider creates the algorithm with `create_method` and binds validated layer caches. [Source guide](../development/source-reading.md) maps these stages to code and tests.

## TriAttention

TriAttention scores cached keys with calibrated query statistics. The default runtime schedules a private destination when a request becomes eligible. After forward and sampling, the worker copies selected KV into that destination. Once the host accepts the output, the scheduler can commit the shorter physical history. Semantic positions continue to advance. See [selection and transaction boundaries](ascend-adaptation-vs-triattention-vllm.md).

## AoH dynamic window

The experimental [AoH](https://github.com/ernie-research/AoH) backend supplies its own scheduler and provider. It writes KV during attention. It uses neither query calibration nor a post-sampling compression transaction. See [classification](../usage/calibration.md) and [execution and profiling](../usage/serving.md).

**Head assignment.** For each full-attention layer, remove gate rows from the Q projection. FP32 thin QR and a small SVD give the singular values of `KᵀQ`. With normalized singular values `p`, the score is `exp(-∑ p log p)`. Average over Q heads sharing a KV head. The groups with the lowest scores become global, breaking ties by ascending head index. The scheduler uses this table for capacity planning and workers verify the Q/K fingerprint.

**Visibility.** At query index `i`, let `L = i + 1` and `S = prefix_tokens`. Global heads see all history. For a local head the following budget includes the prefix.

`W = min(L, max(min_window_tokens, ceil(window_ratio × L)))`

When `W = L` all positions are visible. Otherwise the head sees `[0,S)` and `[L-W+S,L)`. For `L=6000`, `S=128`, minimum 512 and ratio 0.1, the head sees 128 prefix tokens and the newest 472.

**Storage and execution.** Full-attention blocks split into 128-token pages per layer and KV head. Local heads recycle their own fully expired pages. Global heads append. Recompute reconstructs the mapping from semantic pages and the request's block table. Allocation rounds the largest rank requirement up to logical pages.

On the fast path, prefill uses Ascend fused infer attention with causal or per-row window masks. The prefix and tail share one softmax. If packing exceeds workspace limits, Triton reads pages directly. Leading single-token rows in mixed batches use paged decode. Decode combines the current KV write with split attention and merges partial results. Graph replay uses stable buffers and excludes padding from writes.

**TP balancing.** At TP=2 with two KV heads, optional balancing exchanges selected layers' Q, gate, K, V shards and corresponding output projection columns during model loading. The scheduler and all workers use the same permutation. Disk weights and classification remain unchanged. Balancing total global heads across layers can still leave unequal work within one layer.

## Register another method

Provide a callable `create_backend(options, vllm_config, model_shape)` returning a [CompressionBackend](../../src/vllm_ascend_kvcompress/methods/backend.py). Choose one registration route. Within a process, register the factory before method lookup.

```python
from my_package.method import create_backend
from vllm_ascend_kvcompress import register_method

register_method("my_method", create_backend)
```

For an installed extension, declare the entry point in its package.

```toml
[project.entry-points."vllm_ascend_kvcompress.methods"]
my_method = "my_package.method:create_backend"
```

The [registry](../../src/vllm_ascend_kvcompress/methods/registry.py) trims and lowercases names. Use letters and digits with optional `-` or `_`. Duplicates, mismatched backend names and factories returning a worker method are rejected. Register built-ins through [lazy factories](../../src/vllm_ascend_kvcompress/methods/builtins.py).

- Declare the trigger threshold, required suffix, target capacity and minimum output limit in `MethodRuntimeSpec`. Put worker preparation in `prepare_model_load` and return a [KVCompressionMethod](../../src/vllm_ascend_kvcompress/methods/base.py) from `create_method`.
- With the default provider, `compress(request)` must finish all layer writes and return one `CompressionResult.physical_num_tokens` equal to `runtime_spec.max_physical_num_tokens`. The scheduler owns request and block-table changes.
- Override `create_provider` and `create_scheduler` for a different lifecycle. Query observation and per-layer physical lengths belong to the explicitly selected, unmaintained [legacy adapter](../../src/vllm_ascend_kvcompress/extensions/legacy.py). New backends should own these extensions.
- Cover registration, configuration, lifecycle, failure cleanup and numerical behavior in tests. Verify the intended host and workload before making serving or performance claims.

The [frozen method description](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/b3d2ed2692b5575b5ae77b93fc82e32c9119be8e/archive/mod-targeted-20261023/compress-mixed/snapshot/docs/design/methods.md) preserves earlier API and measurement context.
