# KVCompress Project Contributions

English | [简体中文](project-contributions.zh.md)

This page records contributions to the MOD, implementation references, and experiment materials.

## Responsibilities

Jiawan Zhang leads the plugin's mainline implementation, experiments, and reporting.
Ruohao Wei contributes to design discussions and maintains CPU compatibility records for a
candidate host environment. Sichen Liu contributes to design discussions and implemented
V@O with tests and documentation on an experimental branch.

| Contributor | Implementation and design | Experiments | Reports and materials |
| --- | --- | --- | --- |
| Jiawan Zhang ([Jiawan23](https://github.com/Jiawan23)) | Plugin runtime, TriAttention adaptation for Ascend, compression kernels, calibration, hybrid model and TP support, backend refactoring, packaging and integration | Environment setup, benchmark tools, experiment execution, quality and performance analysis | Implementation documentation, experiment reports, version notes, evidence preparation and submission |
| Ruohao Wei ([kotoriqaq0](https://github.com/kotoriqaq0)) | Design discussions; documentation of the candidate host environment and dependency adaptations | CPU compatibility checks and test records during environment preparation | Environment inventory, dependency patches, and compatibility documentation |
| Sichen Liu ([Seas0](https://github.com/Seas0)) | Design discussions; experimental V@O implementation, output observation, and per-head selection | CPU numerical and regression tests for V@O | V@O method documentation, configuration examples, and source attribution |

## Work History

The table includes merged work and work on experimental branches. Merge commits and
whitespace-only changes are not listed separately.

| Work | Fixed commit | Author | Commit date | Branch / status |
| --- | --- | --- | --- | --- |
| Initial plugin | [`f2bedf60f5a5`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/f2bedf60f5a5129309aaed278e7ad521bd40dc9d) | Jiawan Zhang | 2026-08-27 | master |
| Stateful compression and kernels | [`e4a4864c4f0d`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/e4a4864c4f0d4595f768c6c6b340ce9995a25085) | Jiawan Zhang | 2026-08-28 | master |
| Extension Manager integration | [`db18568aa8ce`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/db18568aa8ce01c6d66d4e96b9357fdf766fdcde) | Jiawan Zhang | 2026-09-04 | master |
| vLLM 0.28 compatibility | [`305fd7b7fe02`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/305fd7b7fe02d7d912ff5b1a784b5fc1ff08464b) | Jiawan Zhang | 2026-09-11 | master |
| Public benchmark tools | [`7c0d21144d99`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/7c0d21144d99096736138812f727d6f59a93028a) | Jiawan Zhang | 2026-09-12 | master |
| Automatic calibration | [`1f78d51af71a`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/1f78d51af71ab5201741d4367cbc76d0df23077a) | Jiawan Zhang | 2026-09-15 | master |
| Scoring optimization | [`33b936d9d09d`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/33b936d9d09dd7b246673070aa2e6d8558763f56) | Jiawan Zhang | 2026-09-15 | master |
| Hybrid model and TP support | [`de038e701081`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/de038e7010818532ab2e634c85d2c6fbd4e3028c) | Jiawan Zhang | 2026-09-21 | master |
| 0.7 release preparation | [`e51c566ae027`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/e51c566ae02791349956c5096d8670407e7a5344) | Jiawan Zhang | 2026-09-21 | master |
| V@O implementation | [`df161d3dfaf6`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/df161d3dfaf6212f568080b9e0da3e53784f75f6) | Sichen Liu | 2026-09-21 | draft/vo (unmerged) |
| V@O tests and documentation | [`d327b897811d`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/d327b897811da85c07f3315a4bd9e25ec4a705cb) | Sichen Liu | 2026-09-21 | draft/vo (unmerged) |
| Frontier host compatibility | [`29f5675e4349`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/29f5675e434927990d89229f5321f9e398314a25) | Jiawan Zhang | 2026-09-28 | master |
| Frontier result documentation | [`4f0f798b6cd5`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/4f0f798b6cd581683470d1c4c3359151dac8f8a1) | Jiawan Zhang | 2026-09-28 | master |
| 0.8 release preparation | [`b0899fd559d4`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/b0899fd559d48b1cb1f25787013efbc68462d9f3) | Jiawan Zhang | 2026-09-28 | master |
| Query observation API | [`5ad432689f22`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/5ad432689f22fb053156705af3066726bbf73584) | Jiawan Zhang | 2026-09-28 | master |
| Per-layer state API | [`0565b74ce5a2`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/0565b74ce5a2e5689863dc5fb9e0e266bb61d4e6) | Jiawan Zhang | 2026-09-28 | master |
| Query and APC contract checks | [`0ba1f692dbe9`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/0ba1f692dbe9555fb8b04334dde54626c03d44b4) | Jiawan Zhang | 2026-09-29 | master |
| Mamba prefill accounting fix | [`222b5681ebdc`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/222b5681ebdcb7f3cb5d711e73ea5afb43334730) | Jiawan Zhang | 2026-10-08 | master |
| 0.9 release preparation | [`d8e03f65c9f2`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/d8e03f65c9f2de457955a7c9a8e8ca89dd37365a) | Jiawan Zhang | 2026-10-08 | master |
| Dataset applicability tools | [`10ee72371c78`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/10ee72371c78e7a7f531287fefa3364e1fdebd45) | Jiawan Zhang | 2026-10-11 | master |
| Dataset applicability guide | [`00cc78dc7f34`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/00cc78dc7f3491eecbc79c5068e29aed9f59afc3) | Jiawan Zhang | 2026-10-11 | master |
| 0.10 release preparation | [`0dbc8c8137ca`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/0dbc8c8137caa1d33fdacbc8d1763662fd73f479) | Jiawan Zhang | 2026-10-18 | master |
| KV copy and V3 selection optimization | [`facb8051881d`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/facb8051881de24d86cba2eb3a92c5a760d94c72) | Jiawan Zhang | 2026-10-25 | perf/triattention-kernel-optimizations-v0.11 (unmerged) |
| Dataset size and token estimates | [`b8e005051e8a`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/b8e005051e8a5da097a478e01444b551387f78ac) | Jiawan Zhang | 2026-10-25 | master |
| Qwen3.5 CPU compatibility records | [`199c5e70c1ac`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/199c5e70c1ac2f510b2f8c229469fb41e8eecae6) | Ruohao Wei | 2026-10-26 | perf/qwen35-kvcompress (unmerged) |
| Compression backend and runtime separation | [`e386b112ad23`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/e386b112ad2336197891d2ff4fd2fbd0d8702965) | Jiawan Zhang | 2026-10-29 | refactoring (unmerged) |
| Pinned environment and MMLU-Pro evaluation | [`a17e55187435`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/a17e55187435b3cbd6af0ea7e6d5258a0921f37b) | Jiawan Zhang | 2026-11-01 | refactoring (unmerged) |
| Unified Pujiang evaluation and environment tools | [`2079f21b8355`](https://github.com/vLLM-HUST/vllm-ascend-kvcompress-hust/commit/2079f21b8355be4f43d507edbeab86b16f304464) | Jiawan Zhang | 2026-11-08 | refactoring (unmerged) |
| Benchmark evidence submission | [PR #678](https://github.com/vLLM-HUST/vllm-hust-benchmark/pull/678) · [`1846d358499a`](https://github.com/vLLM-HUST/vllm-hust-benchmark/commit/1846d358499a9712899e3748ab73daa63803e98d) | Jiawan Zhang | 2026-11-15 | benchmark PR #678 |
