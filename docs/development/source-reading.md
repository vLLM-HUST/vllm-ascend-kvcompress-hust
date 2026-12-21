# Reading the source

English | [简体中文](source-reading.zh.md) | [Documentation](../README.md)

Start with [method architecture](../design/methods.md) for the public contract. To trace a request, follow the shared startup sequence, then choose the relevant execution path. Links below point into [the package](../../src/vllm_ascend_kvcompress/) and [tests](../../tests/).

## Startup

| Question | Read in order | Test |
| --- | --- | --- |
| How is the plugin discovered and enabled? | [Entry points](../../pyproject.toml) → [registration](../../src/vllm_ascend_kvcompress/host/plugin.py) → [activation and options](../../src/vllm_ascend_kvcompress/core/config.py) | [Configuration](../../tests/test_config.py) |
| Which backend is created? | [Model description](../../src/vllm_ascend_kvcompress/host/model_config.py) → [registry](../../src/vllm_ascend_kvcompress/methods/registry.py) → [built-in factories](../../src/vllm_ascend_kvcompress/methods/builtins.py) | [Registry](../../tests/test_method_registry.py) |
| When are weights and caches available? | [Backend hooks](../../src/vllm_ascend_kvcompress/methods/backend.py) → [worker provider](../../src/vllm_ascend_kvcompress/runtime/provider.py) → [layout checks](../../src/vllm_ascend_kvcompress/host/contracts.py) | [Lifecycle](../../tests/test_lifecycle.py) |

## Trace a TriAttention transaction

1. In the [scheduler](../../src/vllm_ascend_kvcompress/runtime/scheduler.py), follow `after_schedule` from physical length to private block reservation. Compare the plan and anchors in [transaction.py](../../src/vllm_ascend_kvcompress/runtime/transaction.py).
2. Follow `compress_scheduled_requests` in the provider into the [worker method](../../src/vllm_ascend_kvcompress/methods/triattention/method.py). Compare [scoring](../../src/vllm_ascend_kvcompress/methods/triattention/scoring.py) and [selection](../../src/vllm_ascend_kvcompress/methods/triattention/selection.py) with [selection tests](../../tests/test_selection.py).
3. Return to `after_output` and the worker's `before_update_states`. Track one request across pending and active states. Check [coordinate conversion](../../src/vllm_ascend_kvcompress/runtime/coordinates.py) against [scheduler tests](../../tests/test_stateful.py) and [worker tests](../../tests/test_provider_integration.py). Watch for aborts, preemption and delayed release under asynchronous scheduling.

## Trace AoH attention

1. Start at the [backend](../../src/vllm_ascend_kvcompress/methods/aoh/backend.py). Compare [head classification](../../src/vllm_ascend_kvcompress/methods/aoh/classification.py) with [capacity and page mapping](../../src/vllm_ascend_kvcompress/methods/aoh/pages.py).
2. In the [AoH runtime](../../src/vllm_ascend_kvcompress/methods/aoh/runtime.py), follow `AoHScheduler`, `AoHProvider` and `AoHMethod.forward`. Compare [reference attention](../../src/vllm_ascend_kvcompress/methods/aoh/attention.py) with the [device path](../../src/vllm_ascend_kvcompress/methods/aoh/device.py).
3. Read [AoH tests](../../tests/test_aoh.py) for window growth, rank imbalance, preemption and replay. Use [profile tests](../../tests/test_aoh_profile.py) to interpret the counters.

## Host changes and migration

For host upgrades, compare [installed host contracts](../../tests/test_current_host_contract.py) with [ABI bridges](../../src/vllm_ascend_kvcompress/host/compat.py). Read [legacy extension tests](../../tests/test_legacy_extensions.py) only when migrating Query or per-layer state consumers. Refresh the editable installation after changing entry points.
