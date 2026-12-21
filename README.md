# vLLM Ascend KV Compression

English | [简体中文](README.zh.md)

An independent KV-cache compression plugin for vLLM-HUST and vLLM-Ascend-HUST.
TriAttention is the default method. The experimental
[AoH dynamic window](docs/design/methods.md#aoh-dynamic-window) keeps full history
or a growing window per KV head during prefill and decode. The plugin is disabled
by default and activated through Extension Manager or explicit configuration.

See [version history](docs/development/version-history.md) for version changes.
[Evaluations](docs/benchmark/README.md) separate the project-required standard
evaluation from custom evaluations added by this plugin.

## Ownership and maintenance

- School: Huazhong University of Science and Technology (HUST)
- Group: CGCL
- Advisor: Prof. Yao Wan (万瑶)
- Project lead: Sichen Liu (刘思辰), [@Seas0](https://github.com/Seas0)
- Maintainers: Jiawan Zhang (张家万), [@Jiawan23](https://github.com/Jiawan23);
  Ruohao Wei (韦若皓), [@kotoriqaq0](https://github.com/kotoriqaq0); and
  [@Seas0](https://github.com/Seas0)

The team maintains compatibility with vLLM-HUST and
vLLM-Ascend-HUST and publishes this independent plugin through the vLLM-HUST Extension Manager.

## Source and redistribution scope

TriAttention scoring adapts
[TriAttention](https://github.com/WeianMao/triattention) commit
[`a4bc3c8f`](https://github.com/WeianMao/triattention/tree/a4bc3c8f709db60f016ef42c3feb290fd0c00c1b)
and the paper [*TriAttention: Efficient Long Reasoning with Trigonometric KV
Compression*](https://arxiv.org/abs/2604.04921). The Ascend paged-KV runtime
was rewritten and does not copy the reference CUDA kernels.

Repository code and documentation are Apache-2.0. Model weights, datasets,
raw logs, and calibration statistics are not included in the wheel or sdist.
The development-only committed statistics have incomplete model/data
provenance and must not be redistributed merely under this repository's
license. See [NOTICE](NOTICE), [ownership and licensing](docs/development/ownership-and-licensing.md),
and [calibration artifacts](docs/development/calibration-artifacts.md).

## Host compatibility

Use the [host lock](requirements/ascend-host.json) for the matching HUST source commits, Python environment, Triton-Ascend and vendor toolchain. The [extension manifest](src/vllm_ascend_kvcompress/manifests/vllm-hust-extension-v0.3.json) controls discovery and declares host constraints. The plugin also depends on internal v1 scheduler and runner interfaces checked by [host contract tests](tests/test_current_host_contract.py). A version match alone cannot qualify a deployment.

## Quick start

1. [Install](docs/usage/installation.md) the released package on a compatible host or set up the [source environment](docs/development/environment-installation.md).
2. Copy the [dense TriAttention example](examples/triattention.json), [Qwen3.5 TriAttention example](examples/qwen3.5-35b-a3b-triattention.json) or [AoH example](examples/aoh.json). Set the [method options](docs/usage/configuration.md) and [prepare the corresponding artifacts](docs/usage/calibration.md).
3. For the source environment, run the following TriAttention example from the repository root with two visible NPUs. Use a local configuration matching the actual attention page size.

```bash
export VLLM_ASCEND_KVCOMPRESS_CONFIG=/absolute/path/to/qwen35-triattention.json
scripts/set_env.sh run b1 -- vllm serve /path/to/Qwen3.5-35B-A3B \
  --tensor-parallel-size 2 --dtype bfloat16 --block-size 128 \
  --no-enable-prefix-caching --no-async-scheduling
```

See [serving and verification](docs/usage/serving.md) for Manager and AoH examples. To roll back the source launch, stop the service, replace `run b1` with `run b0` and restart. For Manager or direct activation follow [deactivation](docs/usage/configuration.md). To remove the package after disabling it, run `python -m pip uninstall vllm-ascend-kvcompress-hust` in the selected environment.

## Runtime

TriAttention samples full-attention layers for scoring and copies selected KV across all bound layers on a private-block transaction. AoH manages visibility and storage per head during attention. On [Qwen3.5 hybrids](docs/design/qwen3.5-35b-a3b-adaptation.md), both preserve semantic RoPE positions and host-managed GDN state. See [method architecture](docs/design/methods.md).

## Conflict matrix

| Feature | TriAttention | AoH (experimental) |
| --- | --- | --- |
| Model | Supported dense attention models and Qwen3.5 text/MoE hybrids | Local Qwen3.5 text/MoE |
| Prefix caching | Private writes with a required prefill suffix | Disable |
| Speculative decoding | Only [explicitly enabled MTP2](docs/design/ascend-adaptation-vs-triattention-vllm.md) under the documented constraints | Disable |
| Async scheduling | Commit after output acceptance, defer source release for queued batches | KV writes during attention |
| Tensor parallelism | TP size must divide KV head count | Same, with additional constraints for head balancing |

Both paths require dense BF16/FP16 KV and a supported full-attention cache group. KV transfer, quantized KV, MLA, active balance scheduling and PP/DP/DCP/PCP greater than one are unsupported. Check the [host constraints](src/vllm_ascend_kvcompress/host/contracts.py) and [troubleshooting guide](docs/usage/troubleshooting.md).

## Configuration and validation

Use the [documentation map](docs/README.md) for configuration, [contributing guide](CONTRIBUTING.md) for development checks and [release guide](docs/development/packaging-and-release.md) for candidate qualification. Verify numerical behavior, quality, performance and HBM usage on the intended host before making claims.

## Canonical MOD metadata

[MOD_METADATA.json](MOD_METADATA.json) records repository identity, responsibility, activation, rollback and evidence scope. Interpret each result within its stated workload and artifact revision.
