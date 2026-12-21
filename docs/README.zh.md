# 文档导航

[English](README.md) | 简体中文

首次部署请从[使用指南](usage/README.zh.md)开始。要比较质量或性能，先[选择评测规程](benchmark/README.zh.md)。

## 部署与验证

| 任务 | 阅读入口 |
| --- | --- |
| 准备宿主或安装 wheel | [安装](usage/installation.zh.md) · [固定开发环境](development/environment-installation.zh.md) |
| 选择并启用方法 | [配置](usage/configuration.zh.md) · [TriAttention 校准与 AoH 分类](usage/calibration.zh.md) |
| 启动服务并确认方法生效 | [服务与性能采集](usage/serving.zh.md) · [故障排查](usage/troubleshooting.zh.md) |
| 比较插件关闭和开启的效果 | [浦江标准评测](benchmark/pujiang-standard.zh.md) · [个性化回归评测](benchmark/custom.zh.md) |

## 理解与扩展插件

- 按[源码阅读指南](development/source-reading.zh.md)跟踪插件从启用到执行的过程。后端注册与生命周期分工见[方法架构](design/methods.zh.md)。
- 模型和设备约束见 [TriAttention 昇腾适配](design/ascend-adaptation-vs-triattention-vllm.zh.md)、[Qwen3.5 混合缓存](design/qwen3.5-35b-a3b-adaptation.zh.md)和[校准产物格式](development/calibration-artifacts.zh.md)。
- 参与开发前阅读[贡献指南](../CONTRIBUTING.zh.md)、[提交规范](development/git-commit.zh.md)、[归属与许可](development/ownership-and-licensing.zh.md)及[打包与发布](development/packaging-and-release.zh.md)。
- [项目分工](development/project-contributions.zh.md)列出参与者职责、实现提交和实验报告出处。

## 历史与证据

[版本记录](development/version-history.zh.md)说明实现变化，[优化记录](optimization/README.zh.md)解释具体优化的取舍。旧规程见[历史归档](archive/README.zh.md)。复核历史结果时，请按[评测原件指南](usage/benchmark-originals.zh.md)下载并校验，保留原有宿主、模型和负载身份。
