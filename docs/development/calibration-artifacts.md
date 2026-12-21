# TriAttention calibration artifacts

English | [简体中文](calibration-artifacts.zh.md) | [Documentation](../README.md)

Use the [preparation guide](../usage/calibration.md) to generate statistics. This page describes the data contract between the [generator](../../src/vllm_ascend_kvcompress/methods/triattention/calibration.py) and the [loader](../../src/vllm_ascend_kvcompress/methods/triattention/stats.py). AoH uses a separate classification format.

The loader lists recognized model types in `SUPPORTED_MODEL_TYPES`, including Llama, Mistral, Qwen2/3 families and Qwen3.5 text/MoE. Check cache layout and host compatibility separately.

## Generation and persistence

The generator runs one Transformers forward pass with `use_cache=False`. It captures queries before RoPE at `q_norm` if present, otherwise `q_proj`. The observed layers must match the model's full-attention indices. The hook accumulates per-head statistics on device without retaining full activations. Half-split RoPE pairs form real and imaginary components.

The writer locks a sibling file and rechecks the target under the lock. It validates generated tensors, releases the temporary model, then writes and atomically replaces the target. A waiting worker validates and reuses the result. Startup never overwrites an existing artifact.

## Generated schema 3

The `.pt` mapping contains `metadata` and `layer_stats` keyed by original full-attention layer index. Let `H` be query heads, `F = rotary_dim / 2` and `D = head_dim - rotary_dim`.

| Tensor | Generated shape | Meaning |
| --- | --- | --- |
| `q_mean_real`, `q_mean_imag` | `[H, F]` each | Mean real and imaginary query components |
| `q_abs_mean` | `[H, F]` | Mean complex magnitude |
| `inv_freq` | `[F]` | Inverse rotary frequencies |
| `freq_scale_sq` | `[1, F]` | Squared rotary scaling |
| `q_pass_mean` | `[H, D]` when D > 0 | Mean unrotated content for partial RoPE |

## What reuse checks

- The loader uses `torch.load(..., map_location="cpu", weights_only=True)`. It accepts nonempty legacy flat `stats` in preference to structured `layer_stats`. It checks the layer set, compatible model metadata, tensor dimensions and numerical validity. Some tensors may also use KV-head rows. Scaled or non-default RoPE requires exact inverse frequencies. Scaled RoPE also needs scale data.
- For artifacts marked `generator="vllm-ascend-kvcompress-hust"`, the service additionally matches `model`, `model_revision` and `model_source_fingerprint`. For a local directory the fingerprint uses names, sizes and modification times of matching top-level checkpoint, index and config files. It does not hash all weight bytes. Writing a `.pt` inside that directory can change the fingerprint. Remote identifiers use the model ID and revision.
- Metadata records tokenizer identity, input and config hashes, token count, generator version and generation settings. The service does not compare each field with the current deployment. Keep a separate provenance record and regenerate on changes to weights, tokenizer, corpus, RoPE or generation logic. A budget change alone does not require regeneration, but needs quality validation.

See [calibration tests](../../tests/test_calibration.py), [statistics tests](../../tests/test_stats.py) and [distribution boundaries](ownership-and-licensing.md).
