# 使用指南

[English](README.md) | 简体中文 | [文档导航](../README.zh.md)

插件默认关闭。宿主和模型权重需单独准备，示例应与安装的插件代码匹配。

1. 在兼容宿主上[安装并检查插件](installation.zh.md)。
2. [选择方法、配置启用方式](configuration.zh.md)。同一服务选用一种启用方式。
3. 在服务可访问的位置[准备方法产物](calibration.zh.md)。
4. [启动服务并验证](serving.zh.md)能触发所选方法的请求。遇到问题时查看[故障排查](troubleshooting.zh.md)。

| 方法 | 所需产物 | 验证目标 |
| --- | --- | --- |
| TriAttention（默认） | 模型专属 Query 统计，可预生成或首次加载时生成 | 同一请求的调度器提交与 worker 确认 |
| AoH（实验性） | 本地 Qwen3.5 text/MoE 权重的离线分头表 | 在 AoH 性能采样中观察局部头对长序列的窗口注意力 |

质量和性能结论需要[配对评测](../benchmark/README.zh.md)。短请求成功只能说明服务可用。
