# 个性化回归评测

[English](custom.md) | 简体中文 | [评测](README.zh.md)

开发回归与优化对比使用 [five-datasets-fast-v1](../../scripts/benchmark/custom/five-datasets-fast-v1.json)。分层哈希抽样保留[标准评测](pujiang-standard.zh.md)的题序、提示词、图片、答案及工具历史。子集使用独立的预算与到达方式。

| 数据集 | 子集构成 | 每臂请求 | 输出上限 |
| --- | --- | ---: | ---: |
| MMLU-Pro | 14 学科各 1 题 | 14 | 4096 |
| HLE | Gold/Revision × 文本/图像，四层各 2 题 | 8 | 6144 |
| Frontier | Olympiad、Research 各 2 题 | 4 | 4096 |
| SWE | 4 个仓库各 1 任务，每任务首尾请求 | 8 | 2048 |
| Terminal | 2 个单请求任务、2 个双请求任务 | 6 | 2048 |

脚本依次启动 B0 和 B1，五项混合调度，全局并发 32，共 80 条求解请求。随后启动一个 B0 裁判服务为两臂判分，最多 24 条请求，全局并发 16，输出上限 2,048。SWE 与 Terminal 只重放输入，不执行工具或判定任务成功率。

## 准备子集

从仓库根目录使用 Python 3.11。父输入使用标准流程 `prepare-inputs --scope full` 的输出，须包含五份 JSONL 和两份裁判材料。可选的 `plan` 命令只生成子集计划。

```bash
P=../llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1
FAST=scripts/run_custom_benchmark.sh
WORK=../.benchmarks/custom/fast-01
PARENT=../.benchmarks/pujiang/pujiang-run-01/inputs
MODEL=/path/to/Qwen3.5-35B-A3B
"$FAST" plan --protocol "$P" --output "$WORK/plan.json"
"$FAST" prepare --protocol "$P" --inputs "$PARENT" --output "$WORK/inputs"
```

## 选择 B1 配置

**TriAttention。** `configure` 根据[配对模板](../../examples/benchmark/custom-fast-pair.json)创建本地副本，需要指定模型路径与统计文件路径。计时前应预先生成[统计文件](../usage/calibration.zh.md)。

```bash
"$FAST" configure --model-path "$MODEL" --stats-path /path/to/matching-stats.pt \
  --output "$WORK/pair"
PAIR="$WORK/pair/pair.json"
```

**AoH。** 跳过 `configure`。复制同一份配对模板到本地，令 `PAIR` 指向副本，将 `model_path`、`host_prefix` 改为绝对路径。将 `arms.b1.plugin_config` 指向本地 [AoH JSON](../../examples/aoh.json) 的绝对路径，其中 `table_dir` 指向[已准备的分头表](../usage/calibration.zh.md)。脚本对照 `metadata.json` 核验三个数组的哈希，服务还会核验权重。

两臂使用同一组启动参数，TP=2，最大序列数至少 32，关闭前缀缓存，选择两个不同的运行时设备编号。核对回环地址、服务名和端口，留出空闲端口供脚本启动服务。

## 运行与解读

```bash
"$FAST" run --protocol "$P" --inputs "$WORK/inputs" --config "$PAIR" \
  --output ../.benchmarks/results/custom-fast-01
```

- 使用新输出目录。`receipt.json` 记录从输入核验、服务启动、推理、判分到清理的整轮耗时。`within_target` 要求全部请求成功、服务已释放且耗时不超过 1,800 秒。该目标适用于已准备的环境，下载、安装和首次校准另计。
- `report.md` 为摘要，`report.json` 提供吞吐、TTFT、TPOT、时延分位数、失败、截断与未决项。HLE 和 Frontier 复用标准评分器，跳过项保留在子集分母。报告中的 `activation` 字段按事务消息统计，AoH 应使用[方法专用诊断](../usage/serving.zh.md)。
- 在本地保留输入核验结果、源码快照、服务日志、设备采样和原始 SSE。各数据集的请求在时间上重叠，不能把各自的耗时或吞吐相加。
- 快速回归只比较相同子集配置。变更成员或预算时使用新的 profile 身份。标准评测与连续 C8 验收需分别执行相应规程。
