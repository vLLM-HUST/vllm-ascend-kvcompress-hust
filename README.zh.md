# vLLM Ascend KV Compression

[English](README.md) | 简体中文

面向 vLLM-HUST 与 vLLM-Ascend-HUST 的独立 KV 缓存压缩插件。
默认方法为 TriAttention，也可选择实验性的 [AoH 动态比例窗口](docs/design/methods.zh.md#aoh-动态比例窗口)，
在 Prefill 和 Decode 中按 KV 头保留完整历史或动态窗口。
插件默认关闭，通过 Extension Manager 或显式配置启用。

版本变化见[版本记录](docs/development/version-history.zh.md)。
评测区分项目组要求的标准评测和插件补充的个性化评测，见[评测](docs/benchmark/README.zh.md)。

## 归属与维护

- 学校：华中科技大学（HUST）
- 课题组：CGCL
- 指导教师：万瑶教授
- 主要负责人：刘思辰（[@Seas0](https://github.com/Seas0)）
- 当前维护者：张家万（[@Jiawan23](https://github.com/Jiawan23)）、
  韦若皓（[@kotoriqaq0](https://github.com/kotoriqaq0)）、刘思辰
  （[@Seas0](https://github.com/Seas0)）

团队同意持续维护 vLLM-HUST、vLLM-Ascend-HUST 兼容性，并通过 vLLM-HUST
Extension Manager 发布。本项目由 CGCL 独立维护。

## 来源与可再分发范围

TriAttention 评分方法改编自 [TriAttention](https://github.com/WeianMao/triattention) 提交
[`a4bc3c8f`](https://github.com/WeianMao/triattention/tree/a4bc3c8f709db60f016ef42c3feb290fd0c00c1b)
及论文 [*TriAttention: Efficient Long Reasoning with Trigonometric KV
Compression*](https://arxiv.org/abs/2604.04921)。Ascend 分页 KV 运行时为重新实现，
未复制参考仓库的 CUDA 算子。

仓库代码和文档采用 Apache-2.0。模型权重、数据集、原始日志和校准统计不进入
wheel/sdist。仓库中仅供开发使用的统计产物缺少完整模型/数据来源记录，不能仅凭
本仓库许可证进行再分发。详见 [NOTICE](NOTICE)、[归属与许可](docs/development/ownership-and-licensing.zh.md)
和[校准产物说明](docs/development/calibration-artifacts.zh.md)。

## 宿主兼容范围

匹配的 HUST 源码提交、Python 环境、Triton-Ascend 和工具链见[宿主锁文件](requirements/ascend-host.json)。[扩展清单](src/vllm_ascend_kvcompress/manifests/vllm-hust-extension-v0.3.json)声明发现入口和宿主约束。插件还依赖由[宿主契约测试](tests/test_current_host_contract.py)检查的 v1 调度器和运行器内部接口。版本匹配后仍需验证实际部署。

## 快速开始

1. 在兼容宿主上[安装发布包](docs/usage/installation.zh.md)，或准备[源码环境](docs/development/environment-installation.zh.md)。
2. 复制[稠密模型 TriAttention 示例](examples/triattention.json)、[Qwen3.5 TriAttention 示例](examples/qwen3.5-35b-a3b-triattention.json)或 [AoH 示例](examples/aoh.json)。设置[方法选项](docs/usage/configuration.zh.md)，[准备对应产物](docs/usage/calibration.zh.md)。
3. 使用源码环境时，让服务进程可见两张 NPU，在仓库根目录按以下示例启动 TriAttention。选择与实际注意力页大小匹配的本地配置。

```bash
export VLLM_ASCEND_KVCOMPRESS_CONFIG=/absolute/path/to/qwen35-triattention.json
scripts/set_env.sh run b1 -- vllm serve /path/to/Qwen3.5-35B-A3B \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --no-enable-prefix-caching --no-async-scheduling
```

Manager 和 AoH 示例见[服务与验证](docs/usage/serving.zh.md)。源码启动器回退时，停止服务，将 `run b1` 换为 `run b0` 并重启。Manager 或直接启用方式按[配置与启停](docs/usage/configuration.zh.md)禁用。禁用后如需卸载，在对应环境执行 `python -m pip uninstall vllm-ascend-kvcompress-hust`。

## 运行时

TriAttention 抽取部分全注意力层评分，通过私有块事务在全部绑定层搬运选中的 KV。AoH 在注意力执行时按头管理可见范围和存储。对于 [Qwen3.5 混合模型](docs/design/qwen3.5-35b-a3b-adaptation.zh.md)，两种方法都保留语义 RoPE 位置和宿主管理的 GDN 状态。详见[方法架构](docs/design/methods.zh.md)。

## 冲突矩阵

| 功能 | TriAttention | AoH（实验性） |
| --- | --- | --- |
| 模型 | 支持的稠密注意力模型和 Qwen3.5 text/MoE 混合模型 | 本地 Qwen3.5 text/MoE |
| 前缀缓存 | 私有目标块写入，预填充保留必需后缀 | 关闭 |
| 投机解码 | 仅支持满足约束且[显式开启的 MTP2](docs/design/ascend-adaptation-vs-triattention-vllm.zh.md) | 关闭 |
| 异步调度 | 接受输出后提交，已排队批次延迟释放源块 | 在注意力计算中写入 KV |
| 张量并行 | TP 大小必须整除 KV 头数 | 同样要求，分头均衡另有限制 |

两种路径都要求稠密 BF16/FP16 KV 和受支持的全注意力缓存组。不支持 KV transfer、量化 KV、MLA、实际启用的平衡调度及大于 1 的 PP/DP/DCP/PCP。详见[宿主约束](src/vllm_ascend_kvcompress/host/contracts.py)与[故障排查](docs/usage/troubleshooting.zh.md)。

## 配置与验收

配置和使用见[文档导航](docs/README.zh.md)，开发检查见[贡献指南](CONTRIBUTING.zh.md)，候选验收见[打包与发布](docs/development/packaging-and-release.zh.md)。在目标宿主上验证数值行为、质量、性能与 HBM 占用后再作结论。

## MOD 元数据

[MOD_METADATA.json](MOD_METADATA.json) 记录仓库身份、责任人、启用与回退方式及证据范围。各项结果仅适用于记录的负载和产物版本。
