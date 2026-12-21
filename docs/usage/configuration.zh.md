# 配置与启停

[English](configuration.md) | 简体中文 | [使用指南](README.zh.md)

复制与模型匹配的示例到本地 JSON 文件。建议使用调度器和 worker 都能访问的绝对产物路径。示例对应当前源码。

| 方法 | 示例 | `method_config` 必填字段 |
| --- | --- | --- |
| TriAttention | [稠密注意力](../../examples/triattention.json)或 [Qwen3.5-35B-A3B](../../examples/qwen3.5-35b-a3b-triattention.json) | `stats_path`，统计文件路径 |
| AoH（实验性） | [Qwen3.5](../../examples/aoh.json) | `table_dir`，分头表目录 |

[配置读取器](../../src/vllm_ascend_kvcompress/core/config.py)默认使用 `provider="ascend_kvcompress"`、`method="triattention"` 和空的 `method_config` 对象。方法后端自行校验选项。顶层和内置方法会忽略未知字段，请核对拼写。设置 `schema_version` 不生效。

## TriAttention

下表是[解析器](../../src/vllm_ascend_kvcompress/methods/triattention/config.py)在省略字段时使用的默认值。仓库示例覆盖了其中多项。

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `kv_budget` | 2048 | 压缩后保留的物理 KV token 数，包含保护区 |
| `recompute_window` | 128 | 预算到下次触发阈值的间隔，也决定满足条件的前缀缓存命中后必须执行的预填充后缀长度 |
| `min_output_tokens_for_compression` | 0 | 请求 `max_tokens` 的下限，0 表示不限制 |
| `position_policy` | `global` | 全局 top-k 或采用分段配额的 `v3` |
| `protected_prefix_window` / `protected_recent_window` | 0 / 128 | 前缀与最近窗口的非负长度，合计不超过 `kv_budget` |
| `position_segments` | 8 | V3 中段分区数，须为正整数 |
| `score_layer_stride` / `score_chunk_size` | 8 / 512 | 全注意力层采样步长与每次分块评分的 token 数，均须为正整数 |
| `score_aggregation` / `layer_aggregation` | `mean` / `mean` | 分别聚合未来位置和各层的分数，均可选 `mean` 或 `max` |
| `operator_backend` | `auto` | 自动选择，或在兼容平台显式选用 `torch`、`torch_npu`、`triton` |

有效的 `KVCOMPRESS_OPERATOR_BACKEND` 环境变量会覆盖 `operator_backend`。显式请求的算子不可用时，[平台选择器](../../src/vllm_ascend_kvcompress/methods/triattention/platform.py)可回退到同一设备支持的路径。对比算子前核对运行日志。

**页对齐。** `kv_budget`、`recompute_window`、`score_chunk_size` 均须为 128 的正整数倍。预算还须能被实际全注意力页大小整除。Qwen3.5 示例在 1,152-token 页下保留四页（4,608 token）。若页大小为 2,048，4,608 无法对齐，8,192 可容纳四页。修改后需重新评测。详见[缓存布局](../design/qwen3.5-35b-a3b-adaptation.zh.md)。

**触发条件。** 完整预填充后，物理 KV 长度须达到 `kv_budget + recompute_window`，且请求的输出上限须达到最小值。Qwen3.5 示例对应至少 5,632 个物理 token 和 `max_tokens >= 2048`。普通解码可触发首次或后续压缩，还要满足私有块可用性和[投机解码限制](../design/ascend-adaptation-vs-triattention-vllm.zh.md)。提交后不会因为设置了重算窗口而重跑历史 token。

## AoH

使用本地 Qwen3.5 text/MoE 权重和稠密 BF16/FP16 KV，关闭前缀缓存、投机解码及稀疏 KV 卸载。[AoH 选项](../../src/vllm_ascend_kvcompress/methods/aoh/config.py)按头控制可见范围。

- 默认 `prefix_tokens=128`、`min_window_tokens=512`、`window_ratio=0.1`。前缀计入窗口。要求 `0 ≤ prefix_tokens < min_window_tokens` 且比例在 [0, 1] 内。比例为 0 时，达到最小长度后窗口固定。
- 默认 `implementation="auto"` 按头形状和比例精度选择快速路径。示例显式指定 `triton`。对照运行可用 `reference` 配合 `--enforce-eager`。
- `balance_tp=false` 为默认值。示例在 TP=2、两个 KV 头时启用均衡，要求稠密无偏置投影，不支持量化或 LoRA。详见 [AoH 设计](../design/methods.zh.md#aoh-动态比例窗口)。

## 启用与回退

切换方式前停止服务，切换后重启。将 `CONFIG` 设为本地 JSON 文件路径，启动前[准备所需产物](calibration.zh.md)。

```bash
export CONFIG=/absolute/path/to/plugin.json
```

**Extension Manager。** 先清除直接配置的环境变量，在宿主环境中执行以下命令，再通过 `vllm-hust-ext run --` 启动。

```bash
unset VLLM_ASCEND_KVCOMPRESS_ENABLED VLLM_ASCEND_KVCOMPRESS_CONFIG
EXT=org.vllm-hust.ascend-kvcompress
vllm-hust-ext extension configure "$EXT" --file "$CONFIG"
vllm-hust-ext extension enable "$EXT"
vllm-hust-ext extension status "$EXT"
vllm-hust-ext extension check "$EXT"
```

**直接启用。** `VLLM_ASCEND_KVCOMPRESS_CONFIG` 接受已有 JSON 文件路径或内联 JSON，优先于 Manager 保存的配置。只设置它不会启用插件。直接开关为 `0` 时，Manager 仍可通过已启用的扩展列表激活插件。

```bash
export VLLM_PLUGINS=ascend,ascend_kvcompress
export VLLM_ASCEND_KVCOMPRESS_ENABLED=1
export VLLM_ASCEND_KVCOMPRESS_CONFIG="$CONFIG"
```

**源码启动器。** `scripts/set_env.sh run b1 --` 自行设置启用标志和插件列表，要求 `VLLM_ASCEND_KVCOMPRESS_CONFIG` 指向文件。启动器先清除继承的 `VLLM_*` 变量（保留 `VLLM_API_KEY`），再写入自己的设置。

如需通过源码启动器传递额外的 `VLLM_*` 设置，将其放在 `--` 后，例如 `scripts/set_env.sh run b1 -- env VLLM_ASCEND_KVCOMPRESS_EXPERIMENTAL_MTP2=1 vllm serve ...`。[MTP2 开关](../design/ascend-adaptation-vs-triattention-vllm.zh.md)只放开资格检查，宿主仍需单独配置投机解码。

**回退。** Manager 路径执行 `vllm-hust-ext extension disable "$EXT"`。仅在需要丢弃已保存配置时对同一 ID 执行 `extension forget`。直接启用时取消上述两个 `VLLM_ASCEND_KVCOMPRESS_*` 变量，并退出 Manager 包装环境。源码启动器改用 `run b0`。软件包卸载与启用状态相互独立。
