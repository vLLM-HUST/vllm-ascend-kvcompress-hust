# Qwen3.5-35B-A3B 混合缓存

[English](qwen3.5-35b-a3b-adaptation.md) | 简体中文 | [文档导航](../README.zh.md)

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) 混合使用全注意力与 Gated DeltaNet（GDN）。插件管理全注意力 KV，宿主按语义长度推进循环状态。示例使用 BF16 和 TP=2。

## 模型布局

| 属性 | 对适配的影响 |
| --- | --- |
| `qwen3_5_moe_text`，40 个解码层 | 每组为三个 GDN 层和一个全注意力层。仅第 3、7、…、39 层拥有全注意力 KV。 |
| 16 个 Query 头，2 个 KV 头 | TP 大小必须整除 KV 头数。TP=2 时每个 rank 在每层持有一个 KV 头。 |
| 每头 256 维，旋转 64 维 | TriAttention 对旋转部分计算三角评分，对其余 192 维计算内容点积。 |
| 带门控投影的 MoE | 使用真实模型校准。AoH 对头分类时排除 gate 行。 |

## 三种对齐粒度

[宿主校验](../../src/vllm_ascend_kvcompress/host/contracts.py)要求一个全注意力组，对受支持的 Qwen3.5 text/MoE 混合模型允许循环状态组。`mamba_cache_mode` 支持 `none` 和 `align`。

- 注意力内核使用 128-token 块。
- 全注意力管理器可报告 128、1,152 或 2,048 token 的逻辑页，每页分别展开为 1、9 或 16 个内核块。
- 调度器按各缓存组管理器页大小的最小公倍数对齐。即使调度器对齐粒度更大，TriAttention 预算也只需满足全注意力页对齐。

查看调度器绑定日志中的 `attention_logical_block_size` 和 `scheduler_alignment`。[示例预算](../usage/configuration.zh.md)按 1,152-token 页设置，实际布局以运行中的宿主为准。

## 两种方法的行为

[TriAttention](ascend-adaptation-vs-triattention-vllm.zh.md) 提交时修改全注意力块表、长度与写入槽位。步长为 2 时，十个全注意力层中有五层参与评分，十层都执行搬运。[AoH](methods.zh.md#aoh-动态比例窗口) 在注意力执行期间按头管理页，默认每层一个全局 KV 头和一个局部 KV 头。两条路径都保留 RoPE 与 GDN 的语义位置。

旧版 GDN 算子的 `int[]` 元数据接口可通过 `VLLM_ASCEND_KVCOMPRESS_QWEN_GDN_LIST_COMPAT=1` 显式启用[兼容处理](../../src/vllm_ascend_kvcompress/host/compat.py)。已使用 `Tensor?` 接口的算子沿用原路径。使用源码启动器时留意其[环境变量清理规则](../usage/configuration.zh.md)。

复现时记录本地精确 revision 与文件哈希。[历史模型清单](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/aa041953616fa170014a0c7f43fb06bf1c59b846/archive/mod-targeted-20261023/compress-history/snapshot/docs/results/evidence/qwen3.5-35b-a3b-model-manifest.json)仅覆盖 `59d61f3c`，无法验证后续快照 `712cf74392b05026a6db2bf213d343747d1f6d45`。tokenizer、思考模式和生成上限以所选[评测规程](../benchmark/README.zh.md)为准。
