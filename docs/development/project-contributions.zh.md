# KVCompress 项目分工

[English](project-contributions.md) | 简体中文

本文记录该MOD的工作分工、实现出处和实验材料。

## 项目分工

张家万负责插件主线实现、实验执行和报告整理；韦若皓参与方案讨论，并整理了候选宿主环境的
CPU 兼容性记录；刘思辰参与方案讨论，并在实验分支实现了 V@O 方法及配套测试和文档。

| 参与者 | 实现与方案 | 实验 | 报告与材料 |
| --- | --- | --- | --- |
| 张家万（[Jiawan23](https://github.com/Jiawan23)） | 插件运行时、TriAttention Ascend 适配、压缩算子、校准、混合模型与 TP 路径、后端重构及打包集成 | 环境配置、基准工具、实验执行、质量与性能分析 | 实现文档、实验报告、版本说明及证据整理与提交 |
| 韦若皓（[kotoriqaq0](https://github.com/kotoriqaq0)） | 方案讨论；整理候选宿主环境与依赖适配 | CPU 准备阶段的兼容性检查与测试记录 | 环境清单、依赖补丁及兼容性文档 |
| 刘思辰（[Seas0](https://github.com/Seas0)） | 方案讨论；实验性 V@O 方法、输出观测和逐 head 选择 | V@O 的 CPU 数值与回归测试 | V@O 方法文档、配置示例与来源说明 |

## 具体工作

表中包括已合并实现和实验分支工作；合并提交及单纯空白修正不单列。

| 工作 | 固定提交 | 提交者 | 提交时间 | 分支 / 状态 |
| --- | --- | --- | --- | --- |
| 初始插件 | [`f2bedf60f5a5`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/f2bedf60f5a5129309aaed278e7ad521bd40dc9d) | 张家万 | 2026-08-27 | master |
| 有状态压缩与算子 | [`e4a4864c4f0d`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/e4a4864c4f0d4595f768c6c6b340ce9995a25085) | 张家万 | 2026-08-28 | master |
| Extension Manager 集成 | [`db18568aa8ce`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/db18568aa8ce01c6d66d4e96b9357fdf766fdcde) | 张家万 | 2026-09-04 | master |
| vLLM 0.28 适配 | [`305fd7b7fe02`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/305fd7b7fe02d7d912ff5b1a784b5fc1ff08464b) | 张家万 | 2026-09-11 | master |
| 公开基准工具 | [`7c0d21144d99`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/7c0d21144d99096736138812f727d6f59a93028a) | 张家万 | 2026-09-12 | master |
| 自动校准 | [`1f78d51af71a`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/1f78d51af71ab5201741d4367cbc76d0df23077a) | 张家万 | 2026-09-15 | master |
| 打分优化 | [`33b936d9d09d`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/33b936d9d09dd7b246673070aa2e6d8558763f56) | 张家万 | 2026-09-15 | master |
| 混合模型与 TP 适配 | [`de038e701081`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/de038e7010818532ab2e634c85d2c6fbd4e3028c) | 张家万 | 2026-09-21 | master |
| 0.7 发布整理 | [`e51c566ae027`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/e51c566ae02791349956c5096d8670407e7a5344) | 张家万 | 2026-09-21 | master |
| V@O 方法实现 | [`df161d3dfaf6`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/df161d3dfaf6212f568080b9e0da3e53784f75f6) | 刘思辰 | 2026-09-21 | draft/vo（未合并） |
| V@O 测试与文档 | [`d327b897811d`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/d327b897811da85c07f3315a4bd9e25ec4a705cb) | 刘思辰 | 2026-09-21 | draft/vo（未合并） |
| Frontier 宿主适配 | [`29f5675e4349`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/29f5675e434927990d89229f5321f9e398314a25) | 张家万 | 2026-09-28 | master |
| Frontier 结果整理 | [`4f0f798b6cd5`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/4f0f798b6cd581683470d1c4c3359151dac8f8a1) | 张家万 | 2026-09-28 | master |
| 0.8 发布准备 | [`b0899fd559d4`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/b0899fd559d48b1cb1f25787013efbc68462d9f3) | 张家万 | 2026-09-28 | master |
| 查询观测接口 | [`5ad432689f22`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/5ad432689f22fb053156705af3066726bbf73584) | 张家万 | 2026-09-28 | master |
| 逐层状态接口 | [`0565b74ce5a2`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/0565b74ce5a2e5689863dc5fb9e0e266bb61d4e6) | 张家万 | 2026-09-28 | master |
| 查询与 APC 契约检查 | [`0ba1f692dbe9`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/0ba1f692dbe9555fb8b04334dde54626c03d44b4) | 张家万 | 2026-09-29 | master |
| Mamba prefill 计数修正 | [`222b5681ebdc`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/222b5681ebdcb7f3cb5d711e73ea5afb43334730) | 张家万 | 2026-10-08 | master |
| 0.9 发布准备 | [`d8e03f65c9f2`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/d8e03f65c9f2de457955a7c9a8e8ca89dd37365a) | 张家万 | 2026-10-08 | master |
| 数据集适用性工具 | [`10ee72371c78`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/10ee72371c78e7a7f531287fefa3364e1fdebd45) | 张家万 | 2026-10-11 | master |
| 数据集适用性文档 | [`00cc78dc7f34`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/00cc78dc7f3491eecbc79c5068e29aed9f59afc3) | 张家万 | 2026-10-11 | master |
| 0.10 发布准备 | [`0dbc8c8137ca`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/0dbc8c8137caa1d33fdacbc8d1763662fd73f479) | 张家万 | 2026-10-18 | master |
| KV 拷贝与 V3 选择优化 | [`facb8051881d`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/facb8051881de24d86cba2eb3a92c5a760d94c72) | 张家万 | 2026-10-25 | perf/triattention-kernel-optimizations-v0.11（未合并） |
| 数据集容量与 token 估算 | [`b8e005051e8a`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/b8e005051e8a5da097a478e01444b551387f78ac) | 张家万 | 2026-10-25 | master |
| Qwen3.5 CPU 兼容性记录 | [`199c5e70c1ac`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/199c5e70c1ac2f510b2f8c229469fb41e8eecae6) | 韦若皓 | 2026-10-26 | perf/qwen35-kvcompress（未合并） |
| 压缩后端与运行时解耦 | [`e386b112ad23`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/e386b112ad2336197891d2ff4fd2fbd0d8702965) | 张家万 | 2026-10-29 | refactoring（未合并） |
| 固定环境与 MMLU-Pro 评测 | [`a17e55187435`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/a17e55187435b3cbd6af0ea7e6d5258a0921f37b) | 张家万 | 2026-11-01 | refactoring（未合并） |
| 浦江评测与环境工具统一 | [`2079f21b8355`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/2079f21b8355be4f43d507edbeab86b16f304464) | 张家万 | 2026-11-08 | refactoring（未合并） |
| 实测材料整理 | [PR #678](https://github.com/vLLM-HUST/vllm-hust-benchmark/pull/678) · [`1846d358499a`](https://github.com/vLLM-HUST/vllm-hust-benchmark/commit/1846d358499a9712899e3748ab73daa63803e98d) | 张家万 | 2026-11-15 | benchmark PR #678 |
