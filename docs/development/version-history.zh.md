# 版本记录

[English](version-history.md) | 简体中文 | [项目简介](../../README.zh.md)

[包版本](../../pyproject.toml)标识当前源码，已发布产物需另行核实。当前接口见[方法架构](../design/methods.zh.md)。

## 未发布变更

- 新增实验性 [AoH 动态比例窗口](../design/methods.zh.md#aoh-动态比例窗口)与[个性化回归评测](../benchmark/custom.zh.md)。

## v0.11.0

- 分离方法后端、共享运行时状态、宿主集成和旧扩展适配器。
- 各插件版本共用[固定 HUST 环境](environment-installation.zh.md)。
- 采用[浦江五数据集评测](../benchmark/pujiang-standard.zh.md)，在同一宿主比较插件关与开，重放 SWE 和 Terminal 公开输入。

## v0.10.0

- 合并 TP 评分同步。
- Qwen3.5 示例采用 4,608-token KV 预算、2,048-token 请求输出门槛和 stride 2 评分。
- MTP2 仍为默认拒绝启动的实验功能。

历史 SWE C4／900 秒配对的[结果范围](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/aa041953616fa170014a0c7f43fb06bf1c59b846/archive/mod-targeted-20261023/compress-history/snapshot/docs/results/README.zh.md)与
[聚合证据](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/aa041953616fa170014a0c7f43fb06bf1c59b846/archive/mod-targeted-20261023/compress-history/snapshot/docs/results/evidence/kvcompress-qwen35-20261017-v010-swe-pair.json)保留精确的宿主、BF16/TP=2 拓扑、负载与正负结果。

## v0.9.0

- 加入供独立压缩方法使用的 method API v1，包括逐层物理状态与 Query 观测契约。

SWE 与 AgentX 属于不同 cohort；历史测量见[结果索引](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/aa041953616fa170014a0c7f43fb06bf1c59b846/archive/mod-targeted-20261023/compress-history/snapshot/docs/results/README.zh.md)及
[完整历史过程](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/aa041953616fa170014a0c7f43fb06bf1c59b846/archive/mod-targeted-20261023/compress-history/snapshot/docs/archive/results/frontier-benchmarking-0.9.zh.md)。

## v0.8.0

- 适配同步后的 vLLM-HUST、vLLM-Ascend-HUST 宿主，不修改宿主源码仓库。

## v0.7.0

- 加入论文 V3 位置策略与实验性 Qwen3.5 支持。
