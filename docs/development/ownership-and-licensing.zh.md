# 项目归属与许可

[English](ownership-and-licensing.md) | 简体中文 | [文档导航](../README.zh.md)

本项目由华中科技大学 CGCL 维护，作为独立的 Extension Manager 插件发布。团队分工见[项目简介](../../README.zh.md)，作者和维护者见[包元数据](../../pyproject.toml)。

## 来源与归属

- 项目采用 [Apache-2.0](../../LICENSE)。保留 [NOTICE](../../NOTICE) 中的 TriAttention 参考快照与 GDN 输出内核来源说明。后者还需保留 [Flash Linear Attention MIT 声明](../../LICENSES/flash-linear-attention-MIT.txt)。
- 有效秩分类思路来自 [AoH](https://github.com/ernie-research/AoH)。比较实现时记录上游提交。
- [评分器定义](../../scripts/benchmark/pujiang_standard/graders.py)保留提示词来源和 CC BY 4.0 归属。数据访问与再分发按各数据集条款处理。

## 分发边界

wheel 包含插件、清单和许可材料。源码分发包还按 [MANIFEST.in](../../MANIFEST.in) 选择文档、示例、脚本、依赖说明及测试。内置校准文本随生成器源码提供。

[artifacts](../../artifacts/) 下已跟踪的四份 `.pt` 仅作开发或历史输入，包括两份早期 Qwen2.5-Coder 文件及两份分别用于 Qwen2.5 和 Qwen3.5 的 v3 文件。构建时排除此目录。进入 Git 不代表已获再分发授权或适合部署。

发布物中排除权重、tokenizer 文件、用户语料、新生成的统计与 AoH 分头表、原始提示词、日志和性能剖面。单独分发派生产物前，核对上游授权，记录模型和 tokenizer 版本、输入来源、生成器提交、参数与校验值。实测证据见[评测原件](../usage/benchmark-originals.zh.md)。
