# User guide

English | [简体中文](README.zh.md) | [Documentation](../README.md)

The plugin starts disabled. Use the examples from the same checkout as your installed plugin. Provision model weights and the Ascend host separately.

1. [Install and validate](installation.md) the plugin on a compatible host.
2. [Choose a method and configure activation](configuration.md). Use one activation route per service.
3. [Prepare the method artifacts](calibration.md) in a location accessible to the service.
4. [Serve and verify](serving.md) a request that exercises the selected method. If it fails, use [troubleshooting](troubleshooting.md).

| Method | Prepare | Verify |
| --- | --- | --- |
| TriAttention (default) | Model-specific query statistics, generated ahead of time or on first load | A scheduler commit and worker acknowledgement for the same request |
| AoH (experimental) | Offline head classification for local Qwen3.5 text/MoE weights | Windowed attention on a long sequence with local heads, visible in an AoH profile |

Use [paired evaluations](../benchmark/README.md) for quality and performance claims. A successful request only checks service availability.
