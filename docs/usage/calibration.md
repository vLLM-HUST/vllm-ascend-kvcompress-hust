# Prepare method artifacts

English | [简体中文](calibration.zh.md) | [User guide](README.md)

Prepare only the artifact for the [selected method](configuration.md). Run commands in the host environment from the repository root. For the source overlay, prefix Python or calibration commands with `scripts/set_env.sh run b0 --`. Keep generated files outside the model directory and out of Git.

```bash
export MODEL=/path/to/Qwen3.5-35B-A3B
```

## TriAttention query statistics

**Automatic generation.** Set `stats_path` to a file in a writable directory. With `auto_calibrate=true` (default), a worker generates missing statistics under a file lock before loading serving weights. Other workers reuse the result. A failed validation stops startup without replacing the file.

Use `calibration_input_path` for a representative, licensed UTF-8 corpus. The built-in text is for integration checks. `calibration_local_files_only=true` restricts model and tokenizer loading to local files. With TP > 1, the temporary model uses Accelerate's automatic device map. Expose both NPUs for the BF16 example.

**Offline generation.** To avoid calibration during startup or allow read-only access by the service account, use the CLI with the same model, tokenizer and revisions as the service.

```bash
vllm-ascend-kvcompress-calibrate \
  --model "$MODEL" --input /path/to/licensed-calibration.txt \
  --output /path/to/qwen35-stats.pt --max-length 4096 \
  --device-map auto --dtype bfloat16 \
  --attn-implementation eager --local-files-only
```

Set `stats_path` to that output and `auto_calibrate=false` to require a prebuilt file. The CLI reuses an existing valid file unless `--force` is supplied. Use a fresh path when changing weights, tokenizer or corpus. [Artifact checks](../development/calibration-artifacts.md) cover only part of that provenance.

| Generation option | Default | Constraint |
| --- | --- | --- |
| `calibration_max_length` | 4096 | Token limit, at least 128 |
| `calibration_device` | `auto` | Worker device or an explicit device such as `npu:0` |
| `calibration_attn_implementation` | `eager` | Also accepts `sdpa` or `flash_attention_2` if supported by the host |
| `calibration_local_files_only` | `false` | Set to `true` for local loading |

## AoH head classification

Use the local `config.json` and original safetensors weights. Choose a fresh output directory to avoid overwriting an existing table.

```bash
python -m vllm_ascend_kvcompress.methods.aoh.classification \
  --model "$MODEL" --output dev/aoh-qwen35
```

Set `table_dir` to this directory. The [example](../../examples/aoh.json) uses a path relative to each process's working directory. Use an absolute path if processes start elsewhere. Keep `eff_rank.npy`, `eff_rank_kv.npy`, `head_classification.npy` and `metadata.json` together. The scheduler needs the table at startup. Workers also verify the Q/K fingerprint before loading weights.

In `head_classification.npy`, 1 denotes a global head and 0 a local head. By default, half of each layer's KV heads (rounded up) are global. For this two-head model, `--global-heads 2` gives an all-global control. Optionally record a full upstream SHA with `--upstream-commit`. Regenerate after a weight change. Continue to [serving](serving.md).
