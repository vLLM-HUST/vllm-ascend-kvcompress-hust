# Troubleshooting

English | [简体中文](troubleshooting.zh.md) | [User guide](README.md)

| Symptom | Check and recover |
| --- | --- |
| Manager validation or activation fails | Verify the host interpreter and [installation](installation.md). Run `extension status` and `extension check` with the extension ID after enabling. |
| Missing `fla_npu` or Ascend libraries | Check the [locked wheel, SDK paths and launcher](../development/environment-installation.md). Test `import fla_npu.ops.ascendc` in the same environment with the device available. |
| `triton.backends.ascend` missing or `cann_get_soc_name` fails | For a missing module, use the source launcher and check `triton.__file__`. If the module loads but architecture detection fails, check driver availability and device allocation. |
| Plugin appears inactive | Check the [activation route](configuration.md), `VLLM_PLUGINS` and any direct configuration overriding Manager. Restart after changes. The B1 launcher requires an existing file. |
| Startup rejects the cache layout | Check actual attention pages and budget alignment, KV dtype, TP divisibility and [model constraints](../design/qwen3.5-35b-a3b-adaptation.md). |
| Device memory exhausted | Check assigned devices and other processes, reduce concurrency or the KV memory reservation, and check calibration model placement. |

## TriAttention

- **Missing or rejected statistics.** Verify paths, write permissions, revision, local-only loading and Accelerate for TP. Compare [artifact metadata](../development/calibration-artifacts.md). Regenerate at a new path for the actual checkpoint.
- **No commit.** Check the requested output limit, completed prefill, physical length and free destination blocks. Speculative execution further restricts eligibility. Confirm the request continued after the scheduler commit so the worker could acknowledge it.

## AoH

- **Table mismatch.** Check the working directory and all four [classification files](calibration.md). Regenerate the set together for the local weights.
- **Graph or balancing error.** Disable prefix caching and speculative decoding. Check TP and projection constraints. Test `reference` in eager mode with balancing disabled.
- **No visible reduction.** Check the local head count, ratio, length and sampled ranks in the [profile](serving.md). Full replay bypasses Python layer timers.

When reporting a problem include the first error, host and plugin versions, model revision, redacted configuration and relevant log lines. Omit credentials and private inputs.
