# 打包与发布

[English](packaging-and-release.md) | 简体中文 | [文档导航](../README.zh.md)

## 软件包契约

核对 [pyproject.toml](../../pyproject.toml)、[导入包](../../src/vllm_ascend_kvcompress/__init__.py)与[扩展清单](../../src/vllm_ascend_kvcompress/manifests/vllm-hust-extension-v0.3.json)中的插件版本一致。清单的 `0.3-experimental` 标识 schema。

| 接口 | 标识 |
| --- | --- |
| 发行包 | `vllm-ascend-kvcompress-hust` |
| Python 导入包 | `vllm_ascend_kvcompress` |
| Extension Manager | `org.vllm-hust.ascend-kvcompress` |
| 通用插件 | `ascend_kvcompress` |
| 校准 CLI | `vllm-ascend-kvcompress-calibrate` |

## 构建独立候选包

在干净的候选工作树中，使用包含 uv 和 Twine 的打包环境。输出到新目录，避免混入旧构建产物。

```bash
mkdir -p dist
BUILD_DIR=$(mktemp -d dist/candidate.XXXXXXXX) || exit 1
uv build --no-sources --out-dir "$BUILD_DIR"
python -m twine check "$BUILD_DIR"/*.whl "$BUILD_DIR"/*.tar.gz
python -m zipfile -l "$BUILD_DIR"/*.whl
tar -tzf "$BUILD_DIR"/*.tar.gz
sha256sum "$BUILD_DIR"/*.whl "$BUILD_DIR"/*.tar.gz
```

按[分发边界](ownership-and-licensing.zh.md)检查实际归档内容。核验入口点、清单、`LICENSE`、`NOTICE` 和第三方许可声明。排查本地文档、原始输入、权重、校准文件、日志、凭据及 `dev/`。sdist 会递归包含匹配的文档，若声明支持从 sdist 执行某个流程，还需核对所需数据文件齐全。

## 验证与发布

1. 在独立的匹配宿主中用 `--no-deps` 安装该 wheel，移除 `PYTHONPATH` 中的源码路径。验证插件发现、[启用与回退](../usage/configuration.zh.md)，覆盖 Manager 校验、配置、启用、检查、禁用及清除配置。
2. 完成[贡献检查](../../CONTRIBUTING.zh.md)、NPU 数值冒烟和声明的服务场景。固定源码与宿主提交、设备布局、模型、方法产物哈希和负载设置。提前选定[评测规程](../benchmark/README.zh.md)与验收指标。按[证据规则](../usage/benchmark-originals.zh.md)保留失败和退化。
3. 在包索引核对精确版本。禁止覆盖已发布版本。改动后重新构建和验证。按[提交规范](git-commit.zh.md)在授权范围内提交、推送和发布。命令行参数、日志及仓库文件中不得出现令牌。
