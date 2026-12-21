# 选择评测规程

[English](README.md) | 简体中文 | [文档导航](../README.zh.md)

B0 关闭插件，B1 在同一宿主开启插件。两臂固定模型权重、设备映射、服务参数、输入和生成设置。使用[固定环境](../development/environment-installation.zh.md)。

| 目标 | 规程 | 服务管理 |
| --- | --- | --- |
| 检查标准 MMLU-Pro 流程 | [标准评测](pujiang-standard.zh.md) `--scope quick`，200 题 | 手动启动各臂 |
| 执行冻结五项评测 | [标准评测](pujiang-standard.zh.md) `--scope full`，每臂 672 条求解请求 | 手动启动各臂和关闭插件的裁判服务 |
| 开发中快速比较改动 | [个性化评测](custom.zh.md) `five-datasets-fast-v1`，每臂 40 条混合求解请求 | 脚本负责三次服务启停 |

输入与计划放在 `../.benchmarks/`，每轮在 `../.benchmarks/results/` 下使用新目录。保留失败、退化、超时与未决项，单独核验[方法是否执行](../usage/serving.zh.md)。正式结果遵循[原件保管规则](../usage/benchmark-originals.zh.md)。
