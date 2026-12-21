# Custom regression evaluation

English | [简体中文](custom.zh.md) | [Evaluations](README.md)

Use [five-datasets-fast-v1](../../scripts/benchmark/custom/five-datasets-fast-v1.json) for development comparisons. Stratified hash selection preserves the [standard](pujiang-standard.md) case order, prompts, images, answers and tool histories. This profile has its own budgets and arrival pattern.

| Dataset | Membership | Requests/arm | Output cap |
| --- | --- | ---: | ---: |
| MMLU-Pro | One question from each of 14 subjects | 14 | 4096 |
| HLE | Two per Gold/Revision × text/image stratum | 8 | 6144 |
| Frontier | Two Olympiad and two Research questions | 4 | 4096 |
| SWE | One task in each of four repositories, first/last requests | 8 | 2048 |
| Terminal | Two single-request and two paired-request tasks | 6 | 2048 |

The runner starts B0 and B1 in turn for 80 solver requests in total, mixing datasets at global concurrency 32. It then starts a B0 judge for both arms, with up to 24 requests at concurrency 16 and an output cap of 2,048. SWE and Terminal replay inputs without tool execution or task grading.

## Prepare the subset

Run from the repository root with Python 3.11. Use the standard `prepare-inputs --scope full` output containing all five JSONL files and both judge materials. The optional `plan` command only writes the subset specification.

```bash
P=../llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1
FAST=scripts/run_custom_benchmark.sh
WORK=../.benchmarks/custom/fast-01
PARENT=../.benchmarks/pujiang/pujiang-run-01/inputs
MODEL=/path/to/Qwen3.5-35B-A3B
"$FAST" plan --protocol "$P" --output "$WORK/plan.json"
"$FAST" prepare --protocol "$P" --inputs "$PARENT" --output "$WORK/inputs"
```

## Choose the B1 configuration

**TriAttention.** `configure` creates a local copy from the [pair template](../../examples/benchmark/custom-fast-pair.json) and takes the model and statistics paths. Generate the [statistics](../usage/calibration.md) before the timed run.

```bash
"$FAST" configure --model-path "$MODEL" --stats-path /path/to/matching-stats.pt \
  --output "$WORK/pair"
PAIR="$WORK/pair/pair.json"
```

**AoH.** Skip `configure`. Make a local copy of the same pair template, set `PAIR` to its filename and use absolute `model_path` and `host_prefix` paths. Set `arms.b1.plugin_config` to the absolute path of your [AoH JSON](../../examples/aoh.json), with `table_dir` pointing to a [prepared classification](../usage/calibration.md). The runner checks the three array hashes against `metadata.json`. The server also checks the weights.

Both arms need identical serving arguments, TP=2, at least 32 sequences, prefix caching off and two distinct runtime device IDs. Check the loopback address, served name and port. Keep the port free for the runner.

## Run and interpret

```bash
"$FAST" run --protocol "$P" --inputs "$WORK/inputs" --config "$PAIR" \
  --output ../.benchmarks/results/custom-fast-01
```

- Use a fresh output directory. `receipt.json` records wall time from input verification through startup, inference, judging and cleanup. `within_target` requires all requests successful, service release and at most 1,800 seconds. This is a target for a prepared environment, excluding downloads, installation and initial calibration.
- `report.md` summarizes the run. Inspect `report.json` for throughput, TTFT, TPOT, latency percentiles, failures, truncation and unresolved cases. HLE and Frontier reuse the standard graders. Skipped cases remain in the subset denominator. The report’s log-based `activation` field counts transaction messages. For AoH use [method-specific diagnostics](../usage/serving.md).
- Retain input checks, source snapshot, server logs, device samples and raw SSE locally. Requests from different datasets overlap in time, so do not sum their durations or throughputs.
- Compare fast regression runs only within the same profile. Changing membership or budgets requires a new profile identity. Run the standard workload or separate continuous C8 procedure for those claims.
