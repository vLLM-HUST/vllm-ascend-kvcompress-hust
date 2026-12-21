# 贡献指南

[English](CONTRIBUTING.md) | 简体中文

每次修改聚焦一个目标，保留相邻 HUST 仓库的既有改动，明确拒绝不支持的运行时组合。

## 开发环境

按[固定环境指南](docs/development/environment-installation.zh.md)安装可编辑插件和测试工具。在仓库根目录执行以下命令，保持加速宿主栈不变。

## 架构规则

- 宿主接入放在 `host/`，共享请求、缓存和事务逻辑放在 `runtime/`。方法专用选项、产物、校验与执行逻辑放在 `methods/<method>/`。
- 注册返回 `CompressionBackend` 的工厂。后端声明运行时规格，创建 worker 的 `KVCompressionMethod`。自定义生命周期通过覆盖后端的 provider 与调度器工厂实现。避免在公共 provider 中加入方法名称分支。
- 公共层读取 `provider` 和 `method`，将 `method_config` JSON 对象交给后端。各方法校验自身使用的选项。详见[方法架构](docs/design/methods.zh.md)与[源码阅读指南](docs/development/source-reading.zh.md)。

## 必需检查

完整测试需要[已校验的评测原件](docs/usage/benchmark-originals.zh.md)和 `VLLM_HUST_BENCHMARK_ORIGINALS`。冻结评测测试还会使用[标准评测](docs/benchmark/pujiang-standard.zh.md)所述的同级协议仓库。说明缺失的前提条件和跳过的检查。即使禁用了设备后端自动加载，部分[已安装宿主测试](tests/test_current_host_contract.py)在导入昇腾算子时仍会查询 NPU 架构，需要可用的驱动和可见设备。

```bash
scripts/set_env.sh run b0 -- env VLLM_PLUGINS='' TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q
scripts/set_env.sh run b0 -- ruff check .
scripts/set_env.sh run b0 -- ruff format --check .
scripts/set_env.sh run b0 -- python -m compileall -q src tests
git diff --check
```

运行时变更还需使用已分配的空闲设备验证受影响路径。作性能结论前先选择[评测规程](docs/benchmark/README.zh.md)，报告退化并确认服务进程释放设备。遵循[提交规范](docs/development/git-commit.zh.md)。

## 文档维护

中英文页面同步更新。操作步骤归 `usage/`，接口契约归 `design/`，开发流程归 `development/`，可复现评测规程归 `benchmark/`。已有说明、示例 JSON 和锁文件优先链接引用。行为变化时，从[文档导航](docs/README.zh.md)核对默认值、示例、命令、链接及双语锚点。

临时报告和生成产物保存在 `dev/` 等本地忽略目录。实测结果遵循[证据规则](docs/usage/benchmark-originals.zh.md)。
