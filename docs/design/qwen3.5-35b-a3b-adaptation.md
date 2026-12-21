# Qwen3.5-35B-A3B hybrid caches

English | [简体中文](qwen3.5-35b-a3b-adaptation.zh.md) | [Documentation](../README.md)

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) combines full attention with Gated DeltaNet (GDN). The plugin handles full-attention KV while the host advances recurrent state using semantic lengths. The example uses BF16 and TP=2.

## Model layout

| Property | Implication |
| --- | --- |
| `qwen3_5_moe_text`, 40 decoder layers | Each group has three GDN layers followed by full attention. Only layers 3, 7, …, 39 have full-attention KV. |
| 16 query heads, 2 KV heads | TP must divide the KV head count. At TP=2 each rank owns one KV head per layer. |
| 256 dimensions per head, 64 rotary | TriAttention uses a trigonometric term for 64 dimensions and a content dot product for the remaining 192. |
| MoE with gated projections | Calibrate on the real model. AoH excludes gate rows when classifying heads. |

## Three alignment units

The [host checks](../../src/vllm_ascend_kvcompress/host/contracts.py) require one full-attention group and allow recurrent groups for supported Qwen3.5 text/MoE hybrids. Supported `mamba_cache_mode` values are `none` and `align`.

- The attention kernel uses 128-token blocks.
- The full-attention manager can report logical pages of 128, 1,152 or 2,048 tokens. A page expands to 1, 9 or 16 kernel blocks respectively.
- The scheduler aligns across cache groups using the least common multiple of manager page sizes. TriAttention's budget must align to the full-attention page, even when scheduler alignment is larger.

Check `attention_logical_block_size` and `scheduler_alignment` in the scheduler binding log. The [example budget](../usage/configuration.md) assumes 1,152-token pages. Derive the layout from the running host.

## Method-specific behavior

[TriAttention](ascend-adaptation-vs-triattention-vllm.md) changes the full-attention table, lengths and write slots on commit. With stride 2, five of the ten full-attention layers are scored and all ten are copied. [AoH](methods.md#aoh-dynamic-window) instead manages pages per head during attention. With the default classification each layer has one global and one local KV head. Both paths preserve semantic positions for RoPE and GDN.

For legacy GDN operators with the `int[]` metadata ABI, `VLLM_ASCEND_KVCOMPRESS_QWEN_GDN_LIST_COMPAT=1` opts into the [compatibility bridge](../../src/vllm_ascend_kvcompress/host/compat.py). Operators with the `Tensor?` ABI keep their original path. Check [environment filtering](../usage/configuration.md) when using the source launcher.

For reproduction record the exact local revision and file hashes. The [historical model manifest](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/aa041953616fa170014a0c7f43fb06bf1c59b846/archive/mod-targeted-20261023/compress-history/snapshot/docs/results/evidence/qwen3.5-35b-a3b-model-manifest.json) covers revision `59d61f3c` only. It cannot verify the later snapshot `712cf74392b05026a6db2bf213d343747d1f6d45`. Follow the selected [evaluation](../benchmark/README.md) for tokenizer, thinking mode and generation limits.
