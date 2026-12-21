# 浦江标准评测

[English](pujiang-standard.md) | 简体中文 | [评测](README.zh.md)

本规程执行 [five-datasets-20261113-v1](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-standard-v1/standard.json) 及其[运行指南](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-run-guide-v1.json)。[命令行工具](../../scripts/benchmark/pujiang_standard/cli.py)向已启动的服务发送请求。协议与指南哈希由[协议加载器](../../scripts/benchmark/pujiang_standard/protocol.py)检查。较小的混合回归负载见[个性化评测](custom.zh.md)。

## 负载与对照

| 数据集 | 固定任务 | 每臂请求 | 输出上限 | 并发 | 温度 / seed |
| --- | ---: | ---: | ---: | ---: | --- |
| MMLU-Pro | 200 / 12032 | 200 | 8192 | 200，同时到达 | 0 / 0 |
| HLE-Verified | 200 / 1811 | 200 | solver 16384，judge 8192 | 16 | 0 / 17 |
| FrontierScience | 160 / 160 | 160 | solver 16384，judge 8192 | 16 | 0 / 17 |
| SWE 公开轨迹 | 32 任务 | 64 | 2048 | 8 | 0 / 17 |
| Terminal 公开轨迹 | 32 任务 | 48 | 2048 | 8 | 0 / 17 |

`quick` 只选 MMLU200。`full` 选择全部五项冻结题单。HLE 包含 Gold 文本/图像（64/10）与 Revision 文本/图像（113/13）。Frontier 包含 100 道 Olympiad 和 60 道 Research 题。SWE 和 Terminal 重放每个任务首尾合格请求，只有一条时不复制。

使用 Qwen3.5-35B-A3B BF16、TP=2 和两张已分配的 Ascend 910B2。两臂共用相同的[服务参数](../../examples/benchmark/pair.json)，关闭前缀缓存，图执行和异步调度沿用宿主默认值。32,768-token 上下文能容纳最长允许轨迹及其输出。其他长题若放不下完整输出预算，记为失败。

保持冻结请求预算不变。另行执行的 MMLU 有效算力专项上限为 256 token，低于 Qwen3.5 示例的输出门槛，需与 8,192-token 质量评测分开保存。

## 1. 核验协议与生成计划

从插件仓库根目录使用 Bash，示例假设协议仓库位于同级目录。后续步骤沿用这些变量，每次尝试使用新运行 ID。如只跑 MMLU，将 `SCOPE` 改为 `quick`，循环只保留 `mmlu`，跳过裁判步骤。

```bash
DATA=../llm-workloads-and-benchmarks/website-publication/data
P="$DATA/dataset-standard-v1"
G="$DATA/dataset-run-guide-v1.json"
BENCH=scripts/run_benchmark.sh
SCOPE=full
ID=pujiang-run-01
ROOT=../.benchmarks/pujiang
WORK="$ROOT/$ID"
INPUTS="$WORK/inputs"
OUT="../.benchmarks/results/$ID"
MODEL=/path/to/Qwen3.5-35B-A3B
STATS=/path/to/qwen35-stats.pt
(cd "$P" && python3 verify.py)
"$BENCH" verify --protocol "$P" --run-guide "$G"
"$BENCH" plan --protocol "$P" --scope "$SCOPE" --output "$WORK/plan.json"
```

## 2. 准备输入

按来源授权另行准备原文件。在 `ROOT` 下按 [_pujiang_paths](../../scripts/benchmark/pujiang_standard/inputs.py) 的目录布局放置数据。MMLU 需要测试和验证 Parquet 及参考指令，HLE 需要 Gold 与 Revision 的 JSONL，Frontier 需要 Olympiad 与 Research 的 JSONL。可通过 `KVCOMPRESS_BENCH_PYTHON` 指向已有 PyArrow 的解释器，保持宿主依赖不变。脚本将公开轨迹恢复到 `public-agent-traces/` 并检查大小和哈希。

```bash
"$BENCH" prepare-inputs --protocol "$P" --scope "$SCOPE" \
  --pujiang-root "$ROOT" --output "$INPUTS"
```

输出目录必须尚不存在。确认 `manifest.json` 中 `preparation_status=passed`，每项有一份按题单排序的 JSONL，HLE 和 Frontier 另有裁判材料。遇到 `partial` 或 `missing_source`，补齐来源并重新准备后才能报告完整范围。不得补造或截短请求。

## 3. 固定两臂配置

准备[宿主环境](../development/environment-installation.zh.md)与[预生成的 TriAttention 统计](../usage/calibration.zh.md)。示例使用运行时编号 `0,1`。如需调整，先复制模板，修改 `server_env`、可选的 `physical_devices` 和 B1 配置路径，再冻结。插件相对路径以 pair 文件所在目录为基准。

```bash
scripts/set_env.sh check b1
"$BENCH" freeze --protocol "$P" --run-guide "$G" --scope "$SCOPE" \
  --example-pair examples/benchmark/pair.json \
  --model-path "$MODEL" --stats-path "$STATS" \
  --preparation "$INPUTS/manifest.json" --output "$WORK/frozen.json"
PAIR="$WORK/frozen-pair/pair.json"
"$BENCH" check-pair --config "$PAIR" --scope "$SCOPE"
```

核对 `frozen.json` 中的 tokenizer 哈希、启用设置、硬件信息和启动命令。另行确认运行时编号与物理设备的映射。`check-pair` 只检查配置，设备可用性和实际运行情况需单独核实。

## 4. 启动服务并比对 token ID

在服务终端设置相同的变量，无需重复执行生成文件的步骤。按冻结报告中对应臂的命令、`server_env` 和该臂环境启动。以下函数直接从报告读取并执行启动命令，仅使用自己生成且已核对的报告。先启动 B0，等待就绪，保留日志，换臂前停止当前服务。

```bash
mkdir -p "$OUT"
launch_arm() {
  python3 - "$WORK/frozen.json" "$1" <<'PYTHON'
import json, os, sys
from pathlib import Path
identity = json.loads(Path(sys.argv[1]).read_text())["identity"]
arm = identity["commands"][sys.argv[2]]
env = {**os.environ, **identity["server_env"], **arm["env"]}
os.execvpe(arm["launcher"][0], arm["launcher"], env)
PYTHON
}
launch_arm b0 2>&1 | tee "$OUT/b0.log"
```

另开客户端终端，沿用以上变量。先核验 B0，再将服务切换为 `launch_arm b1 2>&1 | tee "$OUT/b1.log"`，改用 `ARM=b1` 重复循环。地址和服务名须与本地 pair 一致。检查每项 B0 汇总中所有请求均成功且计数无偏差。生成前要求各项 B1 的 `agreement.json` 均为 `match=true`。仅核对 tokenizer 文件无法证明 token ID 一致。

```bash
URL=http://127.0.0.1:18180
NAME=qwen35-eval
ARM=b0
for DS in mmlu hle frontier swe terminal; do
  EXTRA=()
  if [[ "$ARM" == b1 ]]; then
    EXTRA=(--other-tokenize "$OUT/$DS/b0-tokenize/tokenize.jsonl")
  fi
  "$BENCH" tokenize --protocol "$P" --dataset "$DS" --model-path "$MODEL" \
    --base-url "$URL" --served-model "$NAME" --inputs "$INPUTS/$DS.jsonl" \
    --output "$OUT/$DS/$ARM-tokenize" "${EXTRA[@]}"
done
```

## 5. 执行求解与判分

各臂各运行一次以下循环，`ARM` 与当前服务一致。核验后先设 `ARM=b1` 跑 B1。停止 B1 后，在服务终端执行 `launch_arm b0 2>&1 | tee "$OUT/b0-solver.log"`，客户端改用 `ARM=b0` 重复下方循环，再执行判分。MMLU 不设置思考选项，其余数据集使用 `enable_thinking=false`。轨迹保留原始消息和工具，使用 `tool_choice=none` 和新的缓存盐。

```bash
for DS in mmlu hle frontier swe terminal; do
  "$BENCH" run --protocol "$P" --scope "$SCOPE" --dataset "$DS" --arm "$ARM" \
    --base-url "$URL" --served-model "$NAME" --inputs "$INPUTS/$DS.jsonl" \
    --output "$OUT/$DS/$ARM"
done
```

保持 B0 服务运行。判分时 `--arm` 指定**求解结果的来源臂**。`prepare-judge` 在本地按原题序整理有效回答，`judge` 再发送给 B0。

```bash
for DS in hle frontier; do
  for ARM in b0 b1; do
    "$BENCH" prepare-judge --protocol "$P" --dataset "$DS" \
      --solver-output "$OUT/$DS/$ARM" --judge-material "$INPUTS/$DS-judge-material.jsonl" \
      --output "$OUT/$DS/$ARM-ready"
    "$BENCH" judge --protocol "$P" --scope "$SCOPE" --dataset "$DS" --arm "$ARM" \
      --base-url "$URL" --served-model "$NAME" --inputs "$OUT/$DS/$ARM-ready/inputs.jsonl" \
      --output "$OUT/$DS/$ARM-judge"
  done
done
```

| 数据集 | 判分规则 |
| --- | --- |
| MMLU-Pro | 依次按冻结的 `answer is`、`Answer:` 和最后一个独立 A–J 规则[提取答案](../../scripts/benchmark/pujiang_standard/scoring.py)。缺失、越界和失败计错，分母为 200。截断另列。 |
| HLE | 要求正常停止和严格 JSON，包含提取答案、理由、值为 `"yes"` 或 `"no"` 的 `correct`、0–100 整数置信度及 `strict=true`。 |
| Frontier | 读取首个完整 `VERDICT`。Olympiad 接受 `CORRECT` 或 `INCORRECT`。Research 分数范围为 0 到 10，至少 7 分通过。 |
| SWE / Terminal | 仅重放推理请求，不执行工具，任务质量为 `not_measured`。 |

跳过和未决项保留在完整分母中。[评分器身份](../../scripts/benchmark/pujiang_standard/graders.py)绑定提示词与解析策略。可用以下命令离线重解析已有判分输出。返回 `rejudge_required` 时需重新调用裁判。

```bash
"$BENCH" rescore --protocol "$P" --dataset hle \
  --judge-output "$OUT/hle/b1-judge" --output "$OUT/hle/b1-rescored"
```

## 6. 比较与保留证据

```bash
"$BENCH" report --baseline "$OUT/mmlu/b0" --candidate "$OUT/mmlu/b1" \
  --output "$OUT/mmlu/comparison.json"
"$BENCH" readiness --protocol "$P" --run-guide "$G" --scope "$SCOPE" \
  --config "$PAIR" --model-path "$MODEL" --preparation "$INPUTS/manifest.json" \
  --activation-log "$OUT/b1.log" --arm-root "$OUT" --output "$OUT/campaign.json"
```

`report` 比较一组匹配的两臂结果。`readiness` 按上述目录布局收集求解和判分汇总。有执行记录时其整体状态仍可能为 `partial`。逐项检查数量、失败、截断和未决项。保留 `plan.json`、`requests.jsonl`、`summary.json`、日志和 token 核验记录。求解吞吐按成功输出 token 数除以整批墙钟时间计算，裁判耗时单列。TTFT 截至首个内容，TPOT 仅适用于输出多于一个 token 的请求。

按请求核查[执行证据](../usage/serving.zh.md)。日志解析器只统计提交与确认字符串的出现次数。结束后停止服务并确认设备释放。运行指南中的耗时仅为历史参照。连续 4K/16K C8 与[课题四目标](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/docs/topic4-submission-v2-20261119.md)需单独测量并区分基线身份。
