# 准备方法产物

[English](calibration.md) | 简体中文 | [使用指南](README.zh.md)

只准备[所选方法](configuration.zh.md)所需的产物。在宿主环境中从仓库根目录执行。源码环境可给 Python 或校准命令加前缀 `scripts/set_env.sh run b0 --`。产物放在模型目录之外，避免提交到 Git。

```bash
export MODEL=/path/to/Qwen3.5-35B-A3B
```

## TriAttention Query 统计

**首次启动自动生成。** 将 `stats_path` 指向可写目录下的文件。默认 `auto_calibrate=true`，统计缺失时由 worker 在加载服务权重前持锁生成，其他 worker 复用结果。已有文件校验失败会终止启动，原文件保持不变。

用 `calibration_input_path` 指定有代表性且许可明确的 UTF-8 语料。内置文本适合集成检查。`calibration_local_files_only=true` 限制模型和 tokenizer 只从本地加载。TP > 1 时临时模型使用 Accelerate 自动分配设备。BF16 示例需暴露两张 NPU。

**离线生成。** 如需避免启动时校准，或服务账号只有读取权限，使用与服务相同的模型、tokenizer 和 revision 执行 CLI。

```bash
vllm-ascend-kvcompress-calibrate \
  --model "$MODEL" --input /path/to/licensed-calibration.txt \
  --output /path/to/qwen35-stats.pt --max-length 4096 \
  --device-map auto --dtype bfloat16 \
  --attn-implementation eager --local-files-only
```

把 `stats_path` 指向输出文件，设置 `auto_calibrate=false` 可要求文件预先存在。CLI 默认复用有效文件，显式传入 `--force` 才会替换。更换权重、tokenizer 或语料时使用新路径。[产物校验](../development/calibration-artifacts.zh.md)只覆盖部分来源信息。

| 生成选项 | 默认值 | 限制 |
| --- | --- | --- |
| `calibration_max_length` | 4096 | token 截断上限，至少 128 |
| `calibration_device` | `auto` | 使用 worker 设备，也可指定 `npu:0` 等设备 |
| `calibration_attn_implementation` | `eager` | 宿主支持时还可选 `sdpa` 或 `flash_attention_2` |
| `calibration_local_files_only` | `false` | 设为 `true` 限制为本地加载 |

## AoH 离线分头

使用本地 `config.json` 和原始 safetensors 权重。选择新输出目录以免覆盖已有分头表。

```bash
python -m vllm_ascend_kvcompress.methods.aoh.classification \
  --model "$MODEL" --output dev/aoh-qwen35
```

将 `table_dir` 指向此目录。[示例](../../examples/aoh.json)中的路径相对于各进程的工作目录，跨目录运行时改用绝对路径。保留同一目录中的 `eff_rank.npy`、`eff_rank_kv.npy`、`head_classification.npy` 和 `metadata.json`。调度器启动时需要分头表，worker 加载权重前还会核验 Q/K 指纹。

`head_classification.npy` 中 1 表示全局头，0 表示局部头。默认每层一半 KV 头为全局头，向上取整。该模型有两个 KV 头，可用 `--global-heads 2` 生成全局头对照。可用 `--upstream-commit` 记录完整上游提交 SHA。更换权重后重新生成。下一步是[启动服务](serving.zh.md)。
