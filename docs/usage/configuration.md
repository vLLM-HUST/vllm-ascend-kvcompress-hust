# Configuration and activation

English | [简体中文](configuration.zh.md) | [User guide](README.md)

Copy the example for your model to a local JSON file. Use absolute artifact paths shared by the scheduler and workers. Source examples describe this checkout.

| Method | Example | Required field in `method_config` |
| --- | --- | --- |
| TriAttention | [Dense attention](../../examples/triattention.json) or [Qwen3.5-35B-A3B](../../examples/qwen3.5-35b-a3b-triattention.json) | `stats_path`, the statistics file |
| AoH (experimental) | [Qwen3.5](../../examples/aoh.json) | `table_dir`, the classification directory |

The [configuration reader](../../src/vllm_ascend_kvcompress/core/config.py) defaults to `provider="ascend_kvcompress"`, `method="triattention"` and an empty `method_config` object. Each backend validates its own options. Unknown top-level and built-in method fields are ignored, so check spelling. Setting `schema_version` has no effect.

## TriAttention

The [parser](../../src/vllm_ascend_kvcompress/methods/triattention/config.py) supplies these defaults when fields are omitted. The example files override several of them.

| Option | Default | Meaning |
| --- | --- | --- |
| `kv_budget` | 2048 | Physical KV tokens retained after compression, including protected positions |
| `recompute_window` | 128 | Distance from the budget to the next trigger, also the required prefill suffix on eligible prefix-cache hits |
| `min_output_tokens_for_compression` | 0 | Minimum requested `max_tokens`, zero disables this filter |
| `position_policy` | `global` | Global top-k or `v3` with segmented quotas |
| `protected_prefix_window` / `protected_recent_window` | 0 / 128 | Nonnegative lengths with sum at most `kv_budget` |
| `position_segments` | 8 | Positive segment count for V3 |
| `score_layer_stride` / `score_chunk_size` | 8 / 512 | Positive stride across full-attention layers and token count per scoring chunk |
| `score_aggregation` / `layer_aggregation` | `mean` / `mean` | Combine future positions and layers respectively, each accepts `mean` or `max` |
| `operator_backend` | `auto` | Automatic selection or explicit `torch`, `torch_npu` or `triton` for a compatible platform |

A valid `KVCOMPRESS_OPERATOR_BACKEND` overrides `operator_backend`. If a requested operator is unavailable the [platform selector](../../src/vllm_ascend_kvcompress/methods/triattention/platform.py) can fall back to a supported path on the same device. Check runtime logs before comparing operators.

**Alignment.** `kv_budget`, `recompute_window` and `score_chunk_size` must be positive multiples of 128. The budget must also be divisible by the actual full-attention page size. For a 1,152-token page the Qwen3.5 example retains four pages (4,608 tokens). For 2,048-token pages, 4,608 fails alignment and 8,192 fits four pages. Re-evaluate any change. See [cache layout](../design/qwen3.5-35b-a3b-adaptation.md).

**Eligibility.** Once prefill finishes, physical KV length must reach `kv_budget + recompute_window` and the requested output limit must meet the minimum. For the Qwen3.5 example this means at least 5,632 physical tokens and `max_tokens >= 2048`. Ordinary decode can trigger the first or a later transaction. Availability of private blocks and [speculative decoding constraints](../design/ascend-adaptation-vs-triattention-vllm.md) also apply. The window does not cause historical tokens to be rerun after a commit.

## AoH

Use local Qwen3.5 text/MoE weights with dense BF16/FP16 KV. Disable prefix caching, speculative decoding and sparse KV offload. The [AoH options](../../src/vllm_ascend_kvcompress/methods/aoh/config.py) control visibility per head.

- `prefix_tokens=128`, `min_window_tokens=512`, `window_ratio=0.1`. The prefix counts toward the window. Require `0 ≤ prefix_tokens < min_window_tokens` and a ratio in [0, 1]. Zero gives a fixed window once the minimum is reached.
- `implementation="auto"` selects a fast path by shape and ratio precision. The example requests `triton` explicitly. Use `reference` with `--enforce-eager` for comparison.
- `balance_tp=false` by default. The example enables it for TP=2 with two KV heads. This requires dense bias-free projections without quantization or LoRA. See [AoH design](../design/methods.md#aoh-dynamic-window).

## Activation and rollback

Stop the service before switching modes and restart afterwards. Set `CONFIG` to your local JSON path. [Prepare the required files](calibration.md) before starting.

```bash
export CONFIG=/absolute/path/to/plugin.json
```

**Extension Manager.** Clear direct overrides first. Run these commands in the host environment, then launch with `vllm-hust-ext run --`.

```bash
unset VLLM_ASCEND_KVCOMPRESS_ENABLED VLLM_ASCEND_KVCOMPRESS_CONFIG
EXT=org.vllm-hust.ascend-kvcompress
vllm-hust-ext extension configure "$EXT" --file "$CONFIG"
vllm-hust-ext extension enable "$EXT"
vllm-hust-ext extension status "$EXT"
vllm-hust-ext extension check "$EXT"
```

**Direct activation.** The plugin accepts an existing JSON file or inline JSON in `VLLM_ASCEND_KVCOMPRESS_CONFIG`. This setting takes precedence over saved configuration and does not activate the plugin by itself. With the direct flag set to `0`, the Manager can still activate the plugin through its enabled bundle list.

```bash
export VLLM_PLUGINS=ascend,ascend_kvcompress
export VLLM_ASCEND_KVCOMPRESS_ENABLED=1
export VLLM_ASCEND_KVCOMPRESS_CONFIG="$CONFIG"
```

**Source launcher.** `scripts/set_env.sh run b1 --` sets the activation flag and plugin list itself and requires `VLLM_ASCEND_KVCOMPRESS_CONFIG` to point to a file. The launcher clears inherited `VLLM_*` variables except `VLLM_API_KEY` before applying its settings.

To pass an additional `VLLM_*` setting through the source launcher, place it after `--`, for example `scripts/set_env.sh run b1 -- env VLLM_ASCEND_KVCOMPRESS_EXPERIMENTAL_MTP2=1 vllm serve ...`. The [MTP2 guard](../design/ascend-adaptation-vs-triattention-vllm.md) only grants eligibility. The host still needs its own speculative configuration.

**Rollback.** For Manager use `vllm-hust-ext extension disable "$EXT"`. Use `extension forget` with the same ID only to discard the saved configuration. For direct activation unset both `VLLM_ASCEND_KVCOMPRESS_*` settings above and leave the Manager wrapper. For the source launcher switch to `run b0`. Package removal is independent of activation.
