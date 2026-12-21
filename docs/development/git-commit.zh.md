# Git 提交规范

[English](git-commit.md) | 简体中文 | [文档导航](../README.zh.md)

## 标题与正文

每个提交只处理一个逻辑改动。用祈使句概括效果，标题尽量不超过 72 个字符。范围应具体，例如 `perf(triattention): batch TP score reduction` 或 `docs(benchmark): clarify judge inputs`。也可使用 `[Perf][Ascend]` 等项目前缀。

较复杂的改动在标题后空一行，说明原行为、改动、正确性检查及限制，关联相关议题或评审。涉及性能结论时，说明负载、两臂配置和退化，链接固定的[评测证据](../usage/benchmark-originals.zh.md)。发布提交注明版本和候选检查记录。

## 提交前

检查 `git status` 和 `git diff --cached`，保留已有工作，运行[相关检查](../../CONTRIBUTING.zh.md)及 `git diff --check`。排除生成产物、提示词、日志、凭据和 `dev/`。使用维护者指定的身份或仓库本地 Git 配置。修改已有提交、推送或发布需先获授权。
