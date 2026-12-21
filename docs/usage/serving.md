# Serve and verify

English | [简体中文](serving.zh.md) | [User guide](README.md)

After [configuration](configuration.md) and [artifact preparation](calibration.md), expose two available NPUs. The examples use `MODEL` and `CONFIG` from those steps. Start one service at a time.

## Start the service

**TriAttention via Manager.** The following baseline for integration disables prefix caching and asynchronous scheduling.

```bash
export VLLM_PLUGINS=ascend,ascend_kvcompress
vllm-hust-ext run -- vllm serve "$MODEL" --served-model-name kv-demo \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --no-enable-prefix-caching --no-async-scheduling
```

**AoH via the source launcher.** Select the local AoH configuration. The fast path supports `FULL_AND_PIECEWISE`, `FULL_DECODE_ONLY`, `PIECEWISE` and `NONE`. Full replay requires single-token decode. For `reference` replace the graph option with `--enforce-eager`.

```bash
VLLM_ASCEND_KVCOMPRESS_CONFIG="$CONFIG" \
  scripts/set_env.sh run b1 -- vllm serve "$MODEL" --served-model-name kv-demo \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --max-model-len 32768 --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
```

Both methods also support direct activation. After exporting the [direct settings](configuration.md), start the corresponding command at `vllm serve`, omitting the wrapper.

## Check availability and execution

Wait for model loading, then run in another terminal.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kv-demo","prompt":"Explain a cache hit.","max_tokens":128}'
```

A short response checks the HTTP service. Next send a longer request. Use the actual tokenizer length and leave room for generation within `max_model_len`.

- **TriAttention.** With the Qwen3.5 example, try a 6,000-token prompt and `max_tokens=2048`. Check for `KV compression scheduler commit` and `KV compression worker commit acknowledged` with the same request ID and continued generation. Binding logs alone show initialization. See [eligibility and page alignment](configuration.md).
- **AoH.** Enable profiling before launch as shown below. Use a table with local heads and a prompt longer than the configured minimum window (for example 2,048 tokens with the example configuration). Inspect `AOH_PROFILE` for real forward steps and compare `logical_kv_bytes` with `dense_kv_bytes` on ranks with windowed heads. An all-global control or a short prompt can give equal counts. AoH writes during attention and produces no compression commits.

Record model revision, configuration, device layout and request lengths. Use [troubleshooting](troubleshooting.md) for unexpected results and [paired evaluations](../benchmark/README.md) for performance claims.

## AoH profiling

Profiling is off by default. Set these variables before starting the service
to sample the first real step and every 16 steps thereafter.

```bash
export KVCOMPRESS_PROFILE=1
export KVCOMPRESS_PROFILE_DETAIL=1
export KVCOMPRESS_PROFILE_LOG_EVERY=16
export KVCOMPRESS_PROFILE_SINK_DIR="$PWD/dev/aoh-profile"
```

Environment variables override `profile`, `profile_detail`, `profile_log_every`,
`profile_sink_dir` and `profile_sync` in `method_config`. The default interval
is one step with per-layer detail off. Workers log `AOH_PROFILE` and optionally
append to `aoh_rank<rank>_<pid>.jsonl`. A background thread waits for the
stream's last timing event and exports up to eight outstanding samples.
Overflow increments `totals.dropped`. For short debugging runs,
`KVCOMPRESS_PROFILE_SYNC=1` waits and writes at the end of each sampled step,
which affects latency. Samples exclude request IDs and text.

- `host_ms` measures host calls and `npu_ms` measures stream intervals between
  NPU events. `metadata` covers plugin preparation. `model_forward` includes the
  whole model forward and its substeps. Avoid adding it to nested stages.
  Eager and piecewise runs expose the applicable `pack` (KV gather),
  `fia` (causal), `fia_window` (windowed), `prefill` (direct paged), `append`,
  `decode_with_append` and `merge` stages. `mixed_decode_rows` counts the
  leading decode rows handled separately. The reference path reports `reference`.
- `mode` records the host mode. `decode_replay_fraction` tracks the cumulative
  share of single-token batches replayed as full graphs. Replay bypasses
  Python layer callbacks, leaving only outer forward and metadata timers.
  Use the host timeline from `--profiler-config.profiler=torch` and
  `--profiler-config.torch_profiler_dir` for graph kernels and HCCL waits.
- `logical_kv_bytes` and `dense_kv_bytes` count visible and dense KV per query,
  once per GQA group. `kv_write_bytes` counts newly persisted KV.
  `unused_kv_bytes` measures allocated attention page capacity above live KV
  for this batch, including alignment and TP reserves. `idle_split_fraction`
  counts padding and empty splits. `partial_io_bytes` estimates FP32 scratch
  reads and writes for split reduction. Use hardware counters for HBM traffic.
- `tp_kv_pairs` counts visible KV pairs per rank. `tp_layer_imbalance` is one
  minus the sum of layer means divided by the sum of layer maxima across
  ranks. Equal totals can hide per-layer skew. Detail adds `layers` keyed by
  original layer index.

TriAttention accepts the same profiling controls, sampling compression events instead of scheduler steps. Its `profile_sync` defaults to `true`. Look for `KVCOMPRESS_PROFILE`. Clear profiling overrides before timing either method.
