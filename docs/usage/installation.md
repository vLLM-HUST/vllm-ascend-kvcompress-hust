# Installation and compatibility

English | [简体中文](installation.zh.md) | [User guide](README.md)

Choose one installation route. Both require a working Ascend host, drivers and model files. For the Qwen3.5-35B-A3B BF16 examples, provision two suitable NPUs.

## Develop from source

Follow the [environment guide](../development/environment-installation.md) from the repository root. The installer creates an overlay on a prebuilt HUST base, installs the manager and this checkout in editable mode, and checks the [host lock](../../requirements/ascend-host.json). Use `scripts/set_env.sh run b0 -- COMMAND` for setup commands with the plugin off. Skip the wheel installation below.

## Install a released wheel

In the host Python environment, install a compatible Extension Manager (`>=0.3,<0.4`). Set `MANAGER_WHEEL` to the local wheel from a trusted source such as the [pinned release](https://github.com/vLLM-HUST/extension-manager/releases/tag/v0.3.0). Set `KVCOMPRESS_PLUGIN_VERSION` to a published version matching that host. The wheel leaves the hardware stack to the host.

```bash
python -m pip install "$MANAGER_WHEEL"
python -m pip install --no-deps "vllm-ascend-kvcompress-hust==${KVCOMPRESS_PLUGIN_VERSION:?}"
```

## Check the installation

Run in the selected environment. For the source overlay, prefix the command with `scripts/set_env.sh run b0 --`.

```bash
vllm-hust-ext extension validate org.vllm-hust.ascend-kvcompress
```

The [manifest](../../src/vllm_ascend_kvcompress/manifests/vllm-hust-extension-v0.3.json) declares discovery and host constraints. Validation checks that declaration. The runtime also checks host internals, model layout and caches. For multi-device TriAttention calibration, provision the `calibration` extra described in [environment setup](../development/environment-installation.md). Continue to [configuration](configuration.md).
