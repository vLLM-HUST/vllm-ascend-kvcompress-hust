# Pujiang-specified five datasets

[简体中文](pujiang-standard.zh.md) | English | [Evaluations](README.md)

Follow the instructions in the [protocol](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-standard-v1/standard.json) and the [run guide](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-run-guide-v1.json) to execute.

B0 and B1 share the host in `requirements/ascend-host.json`, the same Qwen3.5-35B-A3B BF16 weights, two Ascend 910B2 cards and TP=2. Only B1 reads the plugin configuration. The vLLM 0.18.0 baseline in [topic-4 plan V2](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/docs/topic4-submission-v2-20261119.md) is a separate submission identity.

## Scope

The protocol directory contains task identity and checksums. Restore questions, answers and raw conversations under their own terms. Run [`verify.py`](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/website-publication/data/dataset-standard-v1/verify.py) in that directory, then:

```bash
scripts/run_benchmark.sh verify --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1
scripts/run_benchmark.sh plan --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope full --output /path/to/plan.json
```

`--scope quick` writes MMLU200 only. `--scope full` writes all five profiles. Full is not the upstream datasets in full.

| Dataset | Fixed tasks | Requests per arm | Output cap | Concurrency | Temperature / seed |
| --- | ---: | ---: | ---: | ---: | --- |
| MMLU-Pro | 200 / 12032 | 200 | 8192 | 200 at once | 0 / 0 |
| HLE-Verified | 200 / 1811 | 200 | solver 16384, judge 8192 | 16 | 0 / 17 |
| FrontierScience | 160 / 160 | 160 | solver 16384, judge 8192 | 16 | 0 / 17 |
| SWE public traces | 32 tasks | 64 | 2048 | 8 | 0 / 17 |
| Terminal public traces | 32 tasks | 48 | 2048 | 8 | 0 / 17 |

HLE strata are Gold text 64, Gold image 10, Revision text 113 and Revision image 13. Frontier is Olympiad 100 plus Research 60. Traces keep the first and last eligible request per task and do not duplicate a single request.

The MMLU source is [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) at revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`. The first case id is `mmlu-pro-02804`. Request seed 0 is not a sampling seed. The runner does not set `enable_thinking`, and the UTF-8 SHA256 of the prompt must equal `prompt_sha256`. Scoring extracts `answer is`, then `Answer:`, then the final standalone A–J word. Missing, out-of-range, failed and unreturned answers are incorrect. The denominator stays 200. Length stops are counted separately and still use the same extractor.

## Environment and arms

Install the host with the [environment guide](../development/environment-installation.md). Point `stats_path` in `examples/qwen3.5-35b-a3b-triattention.json` at a writable absolute path. The current example can compress after prefill is complete when physical KV length reaches `kv_budget + recompute_window` (4608+1024) and request `max_tokens` is at least 2048; ordinary decode growth may trigger initial compression. Every formal cap in the five profiles clears that output gate. Compression still requires a scheduler commit and a worker acknowledgement in the B1 log.

```bash
scripts/set_env.sh install b1
scripts/set_env.sh check b1
scripts/set_env.sh check b0
scripts/run_benchmark.sh check-pair \
  --config examples/benchmark/pair.json --scope full
```

The model path in `examples/benchmark/pair.json` is a placeholder. Replace it with the real weights and two free physical cards before serving. Both arms use the same `server_args`: TP=2, BF16, `--max-num-seqs 200`, `--max-model-len 32768`, and `--no-enable-prefix-caching`. 32768 covers a 16384-token trace plus 2048 output tokens. If an HLE or Frontier prompt plus 16384 output tokens does not fit, keep the failed request. The long-context target needs at least 49408 and is not this pair.

B0:

```bash
scripts/set_env.sh run b0 -- python scripts/env/benchmark_host.py \
  -m vllm.entrypoints.cli.main serve /path/to/Qwen3.5-35B-A3B \
  --served-model-name qwen35-eval --port 18180 \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --max-model-len 32768 --max-num-seqs 200 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.85
```

Prefix the same command with the config for B1. `set_env.sh run b1` enables the plugin. B0 disables it.

```bash
VLLM_ASCEND_KVCOMPRESS_CONFIG=/absolute/path/qwen3.5-35b-a3b-triattention.json \
  scripts/set_env.sh run b1 -- python scripts/env/benchmark_host.py \
  -m vllm.entrypoints.cli.main serve /path/to/Qwen3.5-35B-A3B \
  --served-model-name qwen35-eval --port 18180 \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --max-model-len 32768 --max-num-seqs 200 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.85
```

Finish one arm before starting the other.

## Inputs

One JSONL per dataset. Row order matches the `case_id` list in the plan.

MMLU rows carry `prompt` and `answer`. The runner sends that text as one user message.

HLE and Frontier solver rows carry `messages` and `task_sha256`. Put images in the messages. Thinking is off and retries are 0. The judge uses a second JSONL whose `messages` come from the grader, with an 8192 output cap. Run the judge with the plugin off. A judge body counts as correct or incorrect only when it is JSON with a boolean `correct`. Any other body stays unresolved. Judge traffic is outside solver throughput.

Trace rows carry `body`. The canonical JSON SHA256 of `body` must equal `source_body_sha256`. Canonical JSON uses `sort_keys`, `ensure_ascii=false` and separators `(',', ':')`. The runner sends `messages` and `tools` from that body with `tool_choice=none`, a fresh `cache_salt` and `enable_thinking=false`. It does not execute tools. The trace profile pins tokenizer file hashes, not the Transformers package version. The host lock records Transformers 5.18.0 while the profile records 5.14.1. Matching files still do not replace both arms' `/tokenize` token-id hashes. Stop and open a new profile when the files or the two arms' token ids differ. The protocol artifacts do not contain a per-request token-id hash.

## Preparation

`verify` also accepts `--run-guide`. The run guide SHA256 must be `1f8305a89b44fd82fe5cf44be6a930fd33ef537cb8630dc1646f9a7fec68781e`. Timings in that guide belong to reference engine r6. The report keeps them as historical reference, not as this plugin's scores.

MMLU preparation needs `pyarrow` in the current interpreter. Do not install it into the locked host for this. Point `KVCOMPRESS_BENCH_PYTHON` at an interpreter that already has it. HLE and Frontier bind restored source rows by frozen `case_id` and do not resample. SWE and Terminal restore the published files listed in the protocol into `{pujiang-root}/public-agent-traces/`, check file size and SHA256, then check each request-body hash. A failed download or a changed cache stays `missing_source`. The binder does not invent or shorten requests.

```bash
scripts/run_benchmark.sh verify \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --run-guide llm-workloads-and-benchmarks/website-publication/data/dataset-run-guide-v1.json
scripts/run_benchmark.sh prepare-inputs \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope full --pujiang-root ../.benchmarks/pujiang \
  --output ../.benchmarks/pujiang/five-datasets-20261113-v1/inputs
scripts/run_benchmark.sh freeze \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --run-guide llm-workloads-and-benchmarks/website-publication/data/dataset-run-guide-v1.json \
  --scope full \
  --example-pair examples/benchmark/pair.json \
  --model-path /path/to/Qwen3.5-35B-A3B \
  --stats-path /path/to/qwen3.5-35b-a3b-stats-v3.pt \
  --preparation ../.benchmarks/pujiang/five-datasets-20261113-v1/inputs/manifest.json \
  --output ../.benchmarks/pujiang/five-datasets-20261113-v1/readiness.json
```

`examples/benchmark/pair.json` stays a placeholder template. `freeze` writes the model path and calibration file into a local pair next to the result file and does not edit the repository example. Device ids in that local pair are the planned assignment, not proof that those devices are free.

B0 and B1 use the same server arguments. `set_env.sh run` is the only difference: B0 sets `VLLM_ASCEND_KVCOMPRESS_ENABLED=0` and `VLLM_PLUGINS=ascend`; B1 also selects the plugin entry and `VLLM_ASCEND_KVCOMPRESS_CONFIG`. A present config file, a successful install, or HTTP 200 does not show that compression ran. The log must contain both `KV compression scheduler commit` and `KV compression worker commit acknowledged`. Scheduler or cache bind alone is loaded, not triggered.

`tokenize` calls `/tokenize` and compares the arms' token-id hashes. It does not generate. Continuous 4K/16K C8 (60 second warmup, 300 second measured window, concurrency 8) and topic-4 targets 4.1–4.4 stay outside these five profiles. The report leaves them not executed or not measured. A quick check does not replace the five profiles.

## Run and report

```bash
scripts/run_benchmark.sh run --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope quick --dataset mmlu --arm b0 \
  --base-url http://127.0.0.1:18180 --served-model qwen35-eval \
  --inputs /path/to/mmlu.jsonl --output /path/to/mmlu-b0

scripts/run_benchmark.sh run --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope full --dataset hle --arm b1 \
  --base-url http://127.0.0.1:18180 --served-model qwen35-eval \
  --inputs /path/to/hle.jsonl --output /path/to/hle-b1

scripts/run_benchmark.sh prepare-judge \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --dataset hle --solver-output /path/to/hle-b1 \
  --judge-material /path/to/inputs/hle-judge-material.jsonl \
  --output /path/to/hle-b1-judge-ready

scripts/run_benchmark.sh judge --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --scope full --dataset hle --arm b1 \
  --base-url http://127.0.0.1:18181 --served-model qwen35-eval \
  --inputs /path/to/hle-b1-judge-ready/inputs.jsonl --output /path/to/hle-b1-judge

scripts/run_benchmark.sh report \
  --baseline /path/to/mmlu-b0 --candidate /path/to/mmlu-b1 \
  --output /path/to/mmlu-comparison.json
```

For the full scope, repeat both arms for `mmlu`, `hle`, `frontier`, `swe` and `terminal`. Finish both HLE or Frontier solver arms before judging on a plugin-off server. Trace `quality_status` is `not_measured`.

Each output directory contains `plan.json`, `requests.jsonl` and `summary.json`. Throughput is successful output tokens divided by solver wall time, from the first submission to the last completion. TTFT ends at the first content token. TPOT is defined only when output length is greater than one token. The client record does not prove that compression ran.

The effective-compute workload uses MMLU200 with at most 256 output tokens and three rounds per arm. That cap is below the compression gate, so keep it separate from the 8192-token quality profile. The four acceptance targets, C8 and the 32K windows follow [plan V2](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/docs/topic4-submission-v2-20261119.md). Label a quick result as MMLU200 only.

Judge inputs may contain only cases with valid solver answers, in frozen order. Duplicate, unknown, or reordered cases are rejected. Omitted cases remain in the full planned denominator as unfinished and unresolved. Both arms must succeed at `/tokenize`; empty records, failures, or known token-count mismatches cannot establish agreement.

`prepare-judge` reads solver output and the reference-answer material produced by `prepare-inputs`, writing `inputs.jsonl`, skipped cases, and source hashes without model calls. Frontier uses `--dataset frontier` and `frontier-judge-material.jsonl`. `judge` validates the input grader identity before sending requests.

| Dataset | Grading rule |
| --- | --- |
| HLE | Fixed prompt and `ExtractedAnswer` schema containing answer extraction, reasoning, `correct=yes/no`, integer confidence 0–100, and `strict=true`; `strict_json` validation requires normal termination. |
| Frontier Olympiad | Fixed Olympiad prompt; extract the first complete `VERDICT: CORRECT/INCORRECT`. |
| Frontier Research | Fixed Research prompt and 0–10 rubric; extract the first complete numeric `VERDICT`, with success at 7 points or above. |

Grading definitions and source hashes are centralized in [`graders.py`](../../scripts/benchmark/pujiang_standard/graders.py), bound to reference commit `ceeff236d26e1922bc09448322defb7dcbf12b2d`. The module retains prompt provenance and CC BY 4.0 attribution. The HLE judge service must support the required structured output; Frontier uses the `mmlu_extract_first` extraction policy.

Retained judge output with the same grader identity can be reparsed on CPU:

```bash
scripts/run_benchmark.sh rescore \
  --protocol llm-workloads-and-benchmarks/website-publication/data/dataset-standard-v1 \
  --dataset hle --judge-output /path/to/hle-b1-judge \
  --output /path/to/hle-b1-rescored
```

`rescore` parses judge output with a matching grader identity without model calls. A missing or mismatched identity returns `rejudge_required` and requires another `judge` execution. `quality` is `null` when no valid quality result exists. Preparation, judge execution, and offline scoring record their own status; results use separate directories and retain input source hashes.

For HLE, Frontier and both trace profiles, `tokenize` uses the same `enable_thinking=false` setting as generation so that the template suffix matches the actual request.

MMLU extraction exactly follows `extract_answer` from the frozen `mmlu_pro_pyramidkv.py` (file SHA256 `c2237c69f848e2358abe71c68f54143b5c090a81bd4f7915088b19b8ae157801`). It accepts `answer is (B)` and preserves the original answer-is, Answer:, and final standalone A–J word fallback, including match order and case semantics. Standalone means a word boundary, not a separate line. Deterministic rescoring retains input responses and scoring records, without regenerating or replacing tasks.

Both arms use the host default graph execution, compilation and asynchronous scheduling. `--gpu-memory-utilization 0.85` reserves graph-capture headroom. Recheck capacity on new hardware and freeze identical settings for both arms. The launcher applies the same scoped AOT-cache ABI bridge to each arm. Use actual runtime-visible indices for `ASCEND_RT_VISIBLE_DEVICES`. A local pair may separately declare `physical_devices: [6, 7]` for device-node evidence; verify the mapping instead of assuming physical and runtime indices match.
