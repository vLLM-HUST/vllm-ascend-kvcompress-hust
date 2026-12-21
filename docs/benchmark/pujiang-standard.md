# Pujiang standard evaluation

English | [简体中文](pujiang-standard.zh.md) | [Evaluations](README.md)

This procedure implements [five-datasets-20261113-v1](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-standard-v1/standard.json) and its [run guide](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-run-guide-v1.json). The [CLI](../../scripts/benchmark/pujiang_standard/cli.py) drives an existing service. The [protocol loader](../../scripts/benchmark/pujiang_standard/protocol.py) checks the hashes of the protocol and run guide. Use [custom evaluation](custom.md) for the smaller mixed regression workload.

## Workload and comparison

| Dataset | Fixed tasks | Requests per arm | Output cap | Concurrency | Temperature / seed |
| --- | ---: | ---: | ---: | ---: | --- |
| MMLU-Pro | 200 / 12032 | 200 | 8192 | 200 at once | 0 / 0 |
| HLE-Verified | 200 / 1811 | 200 | solver 16384, judge 8192 | 16 | 0 / 17 |
| FrontierScience | 160 / 160 | 160 | solver 16384, judge 8192 | 16 | 0 / 17 |
| SWE public traces | 32 tasks | 64 | 2048 | 8 | 0 / 17 |
| Terminal public traces | 32 tasks | 48 | 2048 | 8 | 0 / 17 |

`quick` selects only MMLU200. `full` selects all five frozen profiles. HLE includes Gold text/image (64/10) and Revision text/image (113/13). Frontier includes 100 Olympiad and 60 Research questions. SWE and Terminal replay the first and last eligible requests per task without duplicating single requests.

Use Qwen3.5-35B-A3B BF16, TP=2 and two allocated Ascend 910B2 devices. Both arms use identical [server arguments](../../examples/benchmark/pair.json), prefix caching off and host defaults for graph execution and asynchronous scheduling. A 32,768-token context fits the longest allowed trace plus output. A longer solver input that cannot fit its full output budget counts as a failure.

Keep the frozen request budgets unchanged. The separate 256-token MMLU effective-compute workload falls below the Qwen3.5 example’s output threshold. Do not combine it with the 8,192-token quality run.

## 1. Verify and plan

Run Bash from the plugin root. The examples assume a sibling protocol checkout. Keep the variables for later steps and choose a new run ID for each attempt. To run only MMLU, change `SCOPE` to `quick`, use only `mmlu` in the loops and skip judging.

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

## 2. Prepare inputs

Obtain authorized source files separately. Match the layout in [_pujiang_paths](../../scripts/benchmark/pujiang_standard/inputs.py) under `ROOT`. MMLU needs test and validation Parquet plus the reference instruction. HLE needs Gold and Revision JSONL, Frontier needs Olympiad and Research JSONL. Use `KVCOMPRESS_BENCH_PYTHON` to select an interpreter with PyArrow without changing the locked host. The script restores public trajectories under `public-agent-traces/` and checks sizes and hashes.

```bash
"$BENCH" prepare-inputs --protocol "$P" --scope "$SCOPE" \
  --pujiang-root "$ROOT" --output "$INPUTS"
```

Use a new output directory. Check `manifest.json` for `preparation_status=passed`, one ordered JSONL per dataset and judge material for HLE and Frontier. For `partial` or `missing_source`, restore missing sources and prepare again before reporting the full scope. Never invent or truncate requests.

## 3. Freeze the pair

Use the [host environment](../development/environment-installation.md) and [prebuilt TriAttention statistics](../usage/calibration.md). The example uses runtime IDs `0,1`. If needed, copy the pair template and adjust `server_env`, optional `physical_devices` and the B1 configuration path before freezing. Relative plugin paths resolve from the pair file.

```bash
scripts/set_env.sh check b1
"$BENCH" freeze --protocol "$P" --run-guide "$G" --scope "$SCOPE" \
  --example-pair examples/benchmark/pair.json \
  --model-path "$MODEL" --stats-path "$STATS" \
  --preparation "$INPUTS/manifest.json" --output "$WORK/frozen.json"
PAIR="$WORK/frozen-pair/pair.json"
"$BENCH" check-pair --config "$PAIR" --scope "$SCOPE"
```

Inspect `frozen.json` for tokenizer hashes, activation settings, hardware and launch commands. Verify runtime-to-physical device mapping independently. `check-pair` checks configuration, leaving device availability and actual execution to the operator.

## 4. Launch and compare token IDs

In a server terminal, set the same variables without rerunning the file creation steps. Run the launch command recorded for the chosen arm, including `server_env` and the arm's environment. The following function reads those values from the freeze report. Use only a report you generated and reviewed, since it supplies the command to execute. Start B0 first. Wait for readiness, save the logs and stop the service before switching arms.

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

In a client terminal with the same variables, verify B0 first. Switch the server to `launch_arm b1 2>&1 | tee "$OUT/b1.log"` and repeat the loop with `ARM=b1`. Match the URL and served name to the local pair. Check each B0 summary for all cases successful and zero count mismatches. Require `match=true` in each B1 `agreement.json` before generation. Comparing tokenizer files alone cannot establish token-ID agreement.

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

## 5. Run solvers and judges

Run this loop once per serving arm, setting `ARM` to match the running server. After token verification run with `ARM=b1`. Stop B1, run `launch_arm b0 2>&1 | tee "$OUT/b0-solver.log"` in the server terminal, then repeat the loop with `ARM=b0` before judging. MMLU leaves the thinking option unset. Other datasets use `enable_thinking=false`. Trace requests carry the original messages and tools with `tool_choice=none` and a fresh cache salt.

```bash
for DS in mmlu hle frontier swe terminal; do
  "$BENCH" run --protocol "$P" --scope "$SCOPE" --dataset "$DS" --arm "$ARM" \
    --base-url "$URL" --served-model "$NAME" --inputs "$INPUTS/$DS.jsonl" \
    --output "$OUT/$DS/$ARM"
done
```

Keep the B0 service running. During judging `--arm` identifies the **source solver**. `prepare-judge` builds the ordered subset with usable answers locally. `judge` sends it to B0.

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

| Dataset | Grading |
| --- | --- |
| MMLU-Pro | [Extract](../../scripts/benchmark/pujiang_standard/scoring.py) the answer using the frozen `answer is`, `Answer:` and final standalone A–J rules in order. Missing, invalid and failed answers count against 200. Record truncation separately. |
| HLE | Require normal completion and strict JSON with extracted answer, reasoning, `correct` equal to `"yes"` or `"no"`, integer confidence 0–100 and `strict=true`. |
| Frontier | Read the first complete `VERDICT`. Olympiad accepts `CORRECT` or `INCORRECT`. Research accepts a score from 0 to 10, passing at 7. |
| SWE / Terminal | Inference replay only. No tools are executed. Task quality is `not_measured`. |

Skipped cases and unresolved grades stay in the full denominator. [Grader identity](../../scripts/benchmark/pujiang_standard/graders.py) binds the prompts and parser. To reparse saved judge output offline, use the following command. A `rejudge_required` result requires new judge calls.

```bash
"$BENCH" rescore --protocol "$P" --dataset hle \
  --judge-output "$OUT/hle/b1-judge" --output "$OUT/hle/b1-rescored"
```

## 6. Compare and retain evidence

```bash
"$BENCH" report --baseline "$OUT/mmlu/b0" --candidate "$OUT/mmlu/b1" \
  --output "$OUT/mmlu/comparison.json"
"$BENCH" readiness --protocol "$P" --run-guide "$G" --scope "$SCOPE" \
  --config "$PAIR" --model-path "$MODEL" --preparation "$INPUTS/manifest.json" \
  --activation-log "$OUT/b1.log" --arm-root "$OUT" --output "$OUT/campaign.json"
```

`report` compares one matched pair. `readiness` collects solver and judge summaries from the directory layout above. Its overall status can remain `partial` when runs are present. Inspect per-dataset counts, failures, truncation and unresolved grades. Keep `plan.json`, `requests.jsonl`, `summary.json`, logs and token checks. Solver throughput uses successful output tokens over batch wall time. Judge time is separate. TTFT ends at first content, and TPOT requires more than one output token.

Check [execution evidence](../usage/serving.md) per request. The log parser only counts commit and acknowledgement strings. Stop services and verify device release. The run guide's timing is historical. Continuous 4K/16K C8 and [Topic 4 targets](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/docs/topic4-submission-v2-20261119.md) require separate measurements and baseline identities.
