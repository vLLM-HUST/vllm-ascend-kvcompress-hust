# Choose an evaluation

English | [简体中文](README.zh.md) | [Documentation](../README.md)

B0 runs the host with the plugin off. B1 enables the plugin on the same host. Keep model weights, device mapping, serving arguments, inputs and generation settings fixed within the pair. Use the [pinned environment](../development/environment-installation.md).

| Goal | Procedure | Service management |
| --- | --- | --- |
| Check the standard MMLU-Pro path | [Standard](pujiang-standard.md) `--scope quick`, 200 questions | Start each arm yourself |
| Run the frozen five-dataset campaign | [Standard](pujiang-standard.md) `--scope full`, 672 solver requests per arm | Start each arm and an uncompressed judge service |
| Compare changes during development | [Custom](custom.md) `five-datasets-fast-v1`, 40 mixed solver requests per arm | The runner starts and stops all three services |

Keep inputs and plans in `../.benchmarks/` and use a fresh directory under `../.benchmarks/results/` for each run. Retain failures, regressions, timeouts and unresolved grades. Check [method execution](../usage/serving.md) separately. Preserve official results according to [benchmark originals](../usage/benchmark-originals.md).
