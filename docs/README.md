# Documentation

English | [简体中文](README.zh.md)

For a first deployment start with the [user guide](usage/README.md). For a comparison, choose an [evaluation](benchmark/README.md) before collecting data.

## Deploy and verify

| Task | Start here |
| --- | --- |
| Set up the host or install a wheel | [Installation](usage/installation.md) · [Pinned development environment](development/environment-installation.md) |
| Choose and enable a method | [Configuration](usage/configuration.md) · [TriAttention calibration and AoH classification](usage/calibration.md) |
| Serve and confirm execution | [Serving and profiling](usage/serving.md) · [Troubleshooting](usage/troubleshooting.md) |
| Compare plugin off and on | [Pujiang standard](benchmark/pujiang-standard.md) · [Custom regression profile](benchmark/custom.md) |

## Understand and extend the plugin

- Follow the [source guide](development/source-reading.md) from plugin activation through model execution. See [method architecture](design/methods.md) for backend registration and lifecycle responsibilities.
- For model and device constraints, read [TriAttention on Ascend](design/ascend-adaptation-vs-triattention-vllm.md), [Qwen3.5 hybrid caches](design/qwen3.5-35b-a3b-adaptation.md) and [calibration artifact format](development/calibration-artifacts.md).
- Before contributing, review [contribution checks](../CONTRIBUTING.md), [commit conventions](development/git-commit.md), [attribution and licensing](development/ownership-and-licensing.md) and [packaging and release](development/packaging-and-release.md).
- See [project contributions](development/project-contributions.md) for responsibilities, implementation commits and experiment references.

## History and evidence

Check [version history](development/version-history.md) for implementation changes and [optimization records](optimization/README.md) for the rationale behind specific changes. The [archive](archive/README.md) contains retired guidance. Use [benchmark originals](usage/benchmark-originals.md) to retrieve historical results with their original host, model and workload identities.
