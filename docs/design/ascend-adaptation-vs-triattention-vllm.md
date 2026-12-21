# TriAttention on Ascend

English | [简体中文](ascend-adaptation-vs-triattention-vllm.zh.md) | [Documentation](../README.md)

The [paper](https://arxiv.org/abs/2604.04921) and [reference implementation](https://github.com/WeianMao/triattention/tree/a4bc3c8f709db60f016ef42c3feb290fd0c00c1b) describe the scoring approach. This plugin implements scoring over paged KV, selection and cache transactions for Ascend. The following lifecycle belongs to the default [TriAttention backend](methods.md).

## Scoring and selection

1. Estimate the relevance of cached keys to future queries using [calibrated statistics](../development/calibration-artifacts.md). The fused mean-score path can read paged keys directly. Operator selection depends on device and dependencies. Inspect the actual selection when comparing kernels.
2. Sample full-attention layers by stride. Normalize head scores and take the maximum across heads. For tensor parallelism (TP), batch the sampled layers into one elementwise MAX all-reduce, then aggregate across layers by mean or maximum.
3. Both policies protect configured prefix and recent windows. `global` selects the highest scores across the remaining positions. `v3` divides the middle into segments and apportions evictions by length. Each segment uses the difference between consecutive cumulative integer quotas, so rounding preserves the total budget.
4. [Selection](../../src/vllm_ascend_kvcompress/methods/triattention/selection.py) returns exactly `kv_budget` positions in original order. Copy their K/V across **all** bound layers, including layers skipped during scoring. Retained keys keep their original RoPE rotation.

## Transaction boundaries

1. **Reserve.** After scheduling, check [eligibility](../usage/configuration.md), skip pending requests and unfinished prefill, and reserve private destination blocks disjoint from the source. If space is insufficient, skip this opportunity. Asynchronous scheduling freezes subsequent steps for the request.
2. **Write.** The worker checks the plan against its own lengths and block table after forward and sampling. It writes the selected KV and records pending state. Source blocks remain readable.
3. **Commit.** Only an accepted output makes the plan ready. Synchronous scheduling commits before the next scheduling pass. Asynchronous scheduling commits on output acknowledgement and defers source release until already queued batches finish.
4. **Activate.** When the request runs again, the worker switches its local block table and acknowledges the commit. If semantic length `S` became physical length `P`, the next semantic position `S` maps to slot `P`. Further decode uses offset `S − P` until the next commit. Finishing or preemption discards the associated request state.

## Prefix caching and speculative decoding

For automatic prefix caching (APC), a prompt meeting both length and output thresholds can reuse at most `max(0, min(prompt_tokens - 1, prompt_tokens - recompute_window))` tokens. The suffix runs through prefill. Shared source blocks retain their original hashes. Compressed destinations stay private.

Ordinary decode can cross the threshold repeatedly. The experimental [MTP2 guard](../../src/vllm_ascend_kvcompress/host/contracts.py) requires `VLLM_ASCEND_KVCOMPRESS_EXPERIMENTAL_MTP2=1`, [Qwen3.5 hybrid](qwen3.5-35b-a3b-adaptation.md), `mamba_cache_mode=align` and `method=mtp` with exactly two draft tokens and no batch-dependent count. Only the final prefill boundary without scheduled drafts can trigger a first transaction. The matching auxiliary MTP cache follows the selected positions during copying and contributes no target-model scores. Draft KV can roll back, so speculative decode cannot trigger further transactions.
