# 源码阅读指南

[English](source-reading.md) | 简体中文 | [文档导航](../README.zh.md)

公开接口见[方法架构](../design/methods.zh.md)。追踪请求时，先读共同的启动过程，再进入对应方法的执行路径。下表链接指向[实现包](../../src/vllm_ascend_kvcompress/)和[测试](../../tests/)。

## 启动过程

| 问题 | 阅读顺序 | 配套测试 |
| --- | --- | --- |
| 如何发现并启用插件？ | [入口声明](../../pyproject.toml) → [注册](../../src/vllm_ascend_kvcompress/host/plugin.py) → [启用与选项](../../src/vllm_ascend_kvcompress/core/config.py) | [配置](../../tests/test_config.py) |
| 如何选择后端？ | [模型描述](../../src/vllm_ascend_kvcompress/host/model_config.py) → [注册表](../../src/vllm_ascend_kvcompress/methods/registry.py) → [内置工厂](../../src/vllm_ascend_kvcompress/methods/builtins.py) | [注册表](../../tests/test_method_registry.py) |
| 何时能访问权重与缓存？ | [后端钩子](../../src/vllm_ascend_kvcompress/methods/backend.py) → [worker provider](../../src/vllm_ascend_kvcompress/runtime/provider.py) → [布局校验](../../src/vllm_ascend_kvcompress/host/contracts.py) | [生命周期](../../tests/test_lifecycle.py) |

## 追踪一次 TriAttention 事务

1. 从[调度器](../../src/vllm_ascend_kvcompress/runtime/scheduler.py)的 `after_schedule` 跟踪物理长度计算和私有块预留。对照 [transaction.py](../../src/vllm_ascend_kvcompress/runtime/transaction.py) 中的计划与锚点。
2. 从 provider 的 `compress_scheduled_requests` 进入 [worker 算法](../../src/vllm_ascend_kvcompress/methods/triattention/method.py)。结合[选择测试](../../tests/test_selection.py)阅读[评分](../../src/vllm_ascend_kvcompress/methods/triattention/scoring.py)与[位置选择](../../src/vllm_ascend_kvcompress/methods/triattention/selection.py)。
3. 回到 `after_output` 和 worker 的 `before_update_states`，跟踪同一请求从 pending 到 active 的变化。对照[调度测试](../../tests/test_stateful.py)和 [worker 测试](../../tests/test_provider_integration.py)阅读[坐标转换](../../src/vllm_ascend_kvcompress/runtime/coordinates.py)，留意中止、抢占及异步调度下的延迟释放。

## 追踪 AoH 注意力

1. 从[后端](../../src/vllm_ascend_kvcompress/methods/aoh/backend.py)开始，对照[分头表生成](../../src/vllm_ascend_kvcompress/methods/aoh/classification.py)与[容量和页映射](../../src/vllm_ascend_kvcompress/methods/aoh/pages.py)。
2. 在 [AoH 运行时](../../src/vllm_ascend_kvcompress/methods/aoh/runtime.py)中跟踪 `AoHScheduler`、`AoHProvider` 和 `AoHMethod.forward`。对比[参考注意力](../../src/vllm_ascend_kvcompress/methods/aoh/attention.py)和[设备执行路径](../../src/vllm_ascend_kvcompress/methods/aoh/device.py)。
3. 结合 [AoH 测试](../../tests/test_aoh.py)理解窗口增长、跨卡不均衡、抢占与重放。计数口径见[性能采集测试](../../tests/test_aoh_profile.py)。

## 宿主变更与迁移

升级宿主时对照[已安装宿主契约](../../tests/test_current_host_contract.py)和 [ABI 兼容处理](../../src/vllm_ascend_kvcompress/host/compat.py)。迁移依赖 Query 观察或逐层状态的下游实现时，参考[旧扩展测试](../../tests/test_legacy_extensions.py)。入口点变化后应刷新可编辑安装。
