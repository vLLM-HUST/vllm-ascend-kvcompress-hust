# 故障排查

[English](troubleshooting.md) | 简体中文 | [使用指南](README.zh.md)

| 现象 | 检查与处理 |
| --- | --- |
| Manager 校验或启用失败 | 核对宿主解释器和[安装方式](installation.zh.md)。启用后用扩展 ID 执行 `extension status` 与 `extension check`。 |
| 缺少 `fla_npu` 或昇腾动态库 | 检查[固定 wheel、SDK 路径与启动器](../development/environment-installation.zh.md)。设备可用时在同一环境测试 `import fla_npu.ops.ascendc`。 |
| 缺少 `triton.backends.ascend` 或 `cann_get_soc_name` 失败 | 缺少模块时使用源码启动器并核查 `triton.__file__`。若模块已加载但无法识别芯片架构，检查驱动与设备分配。 |
| 插件似乎未启用 | 核对[启用方式](configuration.zh.md)、`VLLM_PLUGINS` 和可能覆盖 Manager 的直接配置。修改后重启。B1 启动器需要已存在的文件。 |
| 启动时拒绝缓存布局 | 检查实际注意力页、预算对齐、KV 类型、TP 整除条件及[模型约束](../design/qwen3.5-35b-a3b-adaptation.zh.md)。 |
| 设备显存不足 | 核对分配的设备和其他进程，调低并发或 KV 显存预留，检查校准模型的设备分配。 |

## TriAttention

- **统计缺失或被拒绝。** 检查路径、写权限、revision、本地加载选项和多卡所需的 Accelerate。对照[产物元数据](../development/calibration-artifacts.zh.md)，为实际 checkpoint 在新路径重新生成。
- **没有提交。** 核对请求输出上限、预填充是否完成、物理长度及空闲目标块。投机解码有额外限制。调度器提交后请求还需继续执行，worker 才有机会确认。

## AoH

- **分头表不匹配。** 检查工作目录与四份[分类文件](calibration.zh.md)。针对本地权重重新生成整套文件。
- **图执行或均衡失败。** 关闭前缀缓存与投机解码，核对 TP 和投影限制。可关闭均衡，用 eager 模式运行 `reference` 对照。
- **未观察到可见 KV 减少。** 核查局部头数量、窗口比例、请求长度和[性能采样](serving.zh.md)覆盖的 rank。整图重放会跳过 Python 逐层计时。

报告问题时提供首个错误、宿主和插件版本、模型 revision、脱敏配置及相关日志。移除凭据和私有输入。
