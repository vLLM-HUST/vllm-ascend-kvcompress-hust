# TriAttention 校准产物

[English](calibration-artifacts.md) | 简体中文 | [文档导航](../README.zh.md)

生成步骤见[产物准备指南](../usage/calibration.zh.md)。本页说明[生成器](../../src/vllm_ascend_kvcompress/methods/triattention/calibration.py)和[加载器](../../src/vllm_ascend_kvcompress/methods/triattention/stats.py)之间的数据约定。AoH 使用独立的分头表格式。

加载器的 `SUPPORTED_MODEL_TYPES` 列出支持的模型类型，包括 Llama、Mistral、Qwen2/3 系列及 Qwen3.5 text/MoE。仍需分别核验缓存布局与宿主兼容性。

## 生成与保存

生成器用 Transformers 执行一次 `use_cache=False` 的前向。在应用 RoPE 前优先从 `q_norm` 采集 Query，缺少该模块时从 `q_proj` 采集。观测层须与模型的全注意力层索引一致。钩子在设备上累计逐头统计，无需保留完整激活。half-split RoPE 的前后半部分组成实部和虚部。

写入方在同目录加文件锁，并在锁内复查目标。生成后先校验张量、释放临时模型，再写入临时文件并原子替换目标。等待中的 worker 校验并复用结果。服务启动不会覆盖已有文件。

## 生成格式 schema 3

`.pt` 映射包含 `metadata` 和按原始全注意力层编号索引的 `layer_stats`。设 `H` 为 Query 头数，`F = rotary_dim / 2`，`D = head_dim - rotary_dim`。

| 张量 | 生成形状 | 含义 |
| --- | --- | --- |
| `q_mean_real`、`q_mean_imag` | 各 `[H, F]` | Query 实部和虚部均值 |
| `q_abs_mean` | `[H, F]` | 复数幅值均值 |
| `inv_freq` | `[F]` | 旋转逆频率 |
| `freq_scale_sq` | `[1, F]` | 旋转缩放系数的平方 |
| `q_pass_mean` | D > 0 时为 `[H, D]` | 部分 RoPE 中直通维度的内容均值 |

## 复用时的检查

- 加载器使用 `torch.load(..., map_location="cpu", weights_only=True)`。若存在非空旧式扁平 `stats`，优先读取它，否则读取结构化 `layer_stats`。检查层集合、模型元数据兼容性、张量维度和数值有效性。部分张量也支持按 KV 头排列。缩放或非默认 RoPE 要求准确的逆频率，缩放 RoPE 还需要缩放数据。
- 对标明 `generator="vllm-ascend-kvcompress-hust"` 的产物，服务还核对 `model`、`model_revision`、`model_source_fingerprint`。本地指纹使用模型目录顶层匹配的权重、索引及配置文件的名称、大小和修改时间，不会逐字节哈希全部权重。在该目录写入 `.pt` 也可能改变指纹。远程标识使用模型 ID 与 revision。
- 元数据记录 tokenizer 身份、输入和配置哈希、token 数、生成器版本与生成选项。服务不会逐一对照当前部署检查这些字段。应另存来源记录，权重、tokenizer、语料、RoPE 或生成逻辑变化时重新生成。单独修改预算无需重新生成，但须验证质量。

参见[校准测试](../../tests/test_calibration.py)、[统计测试](../../tests/test_stats.py)与[分发边界](ownership-and-licensing.zh.md)。
