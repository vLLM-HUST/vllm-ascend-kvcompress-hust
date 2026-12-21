# Benchmark originals and evidence

English | [简体中文](benchmark-originals.zh.md) | [Documentation](../README.md)

Use the [historical results index](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/aa041953616fa170014a0c7f43fb06bf1c59b846/archive/mod-targeted-20261023/compress-history/snapshot/docs/results/README.md) for older measurements. [BENCHMARK_ORIGINALS.json](../../BENCHMARK_ORIGINALS.json) pins the original manifests, document links and checksums. A historical result retains the exact implementation, model, host and workload that produced it.

## Retain a new run

1. Save the workload plan, input hashes, exact host and plugin revisions, model identity, configuration and device mapping with the local results under `../.benchmarks/results/`. Include incomplete runs, regressions, service logs and the definition of each metric.
2. Before sharing, remove secrets and private inputs and check [redistribution boundaries](../development/ownership-and-licensing.md). Keep raw evidence and historical measurement narratives in [vllm-hust-benchmark](https://github.com/vLLM-HUST/vllm-hust-benchmark). Local outputs alone do not establish publication.
3. In the plugin repository retain the procedure, implementation, synthetic fixtures and immutable links with checksums. Keep separate profiles and baseline identities distinct.

## Retrieve and verify pinned originals

From the repository root choose an empty or nonexistent directory outside the checkout. If you have already verified a copy, set the variable to that directory and skip the download.

```bash
export VLLM_HUST_BENCHMARK_ORIGINALS=/absolute/external/originals
python scripts/fetch_benchmark_originals.py "$VLLM_HUST_BENCHMARK_ORIGINALS"
python -m pytest -q tests/test_original_custody.py tests/test_document_custody.py \
  tests/test_leaderboard.py tests/test_benchmark_inputs.py
python scripts/kvcompress_leaderboard.py --check
```

The [downloader](../../scripts/fetch_benchmark_originals.py) validates each manifest, file length and SHA-256, rejects unsafe paths and writes files without executing them. Missing or altered bytes fail verification. Rebuilding historical aggregates requires fresh external `--output` and `--frontier-output` files. Keep missing measurements marked as missing.
