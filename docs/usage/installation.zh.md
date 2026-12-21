# 安装与兼容性

[English](installation.md) | 简体中文 | [使用指南](README.zh.md)

以下两种安装方式任选其一。先准备昇腾宿主、驱动与模型文件。Qwen3.5-35B-A3B BF16 示例使用两张匹配的 NPU。

## 从源码开发

从仓库根目录按[环境指南](../development/environment-installation.zh.md)安装。脚本在已构建的 HUST 基座上创建独立环境，安装 Manager 与可编辑的当前插件，并核对[宿主锁文件](../../requirements/ascend-host.json)。准备阶段可用 `scripts/set_env.sh run b0 -- COMMAND` 在插件关闭时执行命令。此路径无需再安装发布包。

## 安装已发布的 wheel

在宿主 Python 环境中安装兼容的 Extension Manager（`>=0.3,<0.4`）。将 `MANAGER_WHEEL` 指向可信来源的本地 wheel，例如[锁定版本的发布包](https://github.com/vLLM-HUST/extension-manager/releases/tag/v0.3.0)。将 `KVCOMPRESS_PLUGIN_VERSION` 设为与宿主匹配的已发布版本。插件 wheel 依赖宿主提供硬件软件栈。

```bash
python -m pip install "$MANAGER_WHEEL"
python -m pip install --no-deps "vllm-ascend-kvcompress-hust==${KVCOMPRESS_PLUGIN_VERSION:?}"
```

## 检查安装

在选定的环境中执行。源码环境可在命令前加 `scripts/set_env.sh run b0 --`。

```bash
vllm-hust-ext extension validate org.vllm-hust.ascend-kvcompress
```

[清单](../../src/vllm_ascend_kvcompress/manifests/vllm-hust-extension-v0.3.json)声明发现入口和宿主约束。`validate` 检查清单，启动时还会检查宿主内部接口、模型布局与缓存。多卡 TriAttention 校准需按[环境指南](../development/environment-installation.zh.md)准备 `calibration` 额外依赖。下一步是[配置](configuration.zh.md)。
