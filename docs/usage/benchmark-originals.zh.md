# 评测原件与证据

[English](benchmark-originals.md) | 简体中文 | [文档导航](../README.zh.md)

旧测量见[历史结果索引](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/aa041953616fa170014a0c7f43fb06bf1c59b846/archive/mod-targeted-20261023/compress-history/snapshot/docs/results/README.zh.md)。[BENCHMARK_ORIGINALS.json](../../BENCHMARK_ORIGINALS.json) 固定原件清单、文档链接和校验值。历史结果保留测量时的实现、模型、宿主和负载身份。

## 保存新评测

1. 本地结果放在 `../.benchmarks/results/`。同时保存负载计划、输入哈希、宿主和插件精确提交、模型身份、配置与设备映射，保留未完成运行、退化、服务日志及指标定义。
2. 共享前移除凭据和私有输入，核对[再分发边界](../development/ownership-and-licensing.zh.md)。原始证据和历史测量叙述放在 [vllm-hust-benchmark](https://github.com/vLLM-HUST/vllm-hust-benchmark)。本地输出不代表已发布。
3. 插件仓库保留规程、实现、合成夹具和带校验值的固定链接。不同负载与基线身份分别保管。

## 下载并校验固定原件

从仓库根目录执行，目标须在源码仓库外且为空或尚不存在。已有经过校验的副本时，将变量设为对应目录并跳过下载。

```bash
export VLLM_HUST_BENCHMARK_ORIGINALS=/absolute/external/originals
python scripts/fetch_benchmark_originals.py "$VLLM_HUST_BENCHMARK_ORIGINALS"
python -m pytest -q tests/test_original_custody.py tests/test_document_custody.py \
  tests/test_leaderboard.py tests/test_benchmark_inputs.py
python scripts/kvcompress_leaderboard.py --check
```

[下载工具](../../scripts/fetch_benchmark_originals.py)检查清单、逐文件长度及 SHA-256，拒绝不安全路径，只写入文件，不执行归档代码。缺失或变更的原件无法通过校验。重建历史聚合数据时需为 `--output` 和 `--frontier-output` 指定仓库外的新文件。缺少原始计时的记录仍标为缺失。
