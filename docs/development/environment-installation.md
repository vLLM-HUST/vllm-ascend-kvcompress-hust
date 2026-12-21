# Pinned HUST environment

English | [简体中文](environment-installation.zh.md) | [Documentation](../README.md)

Run [set_env.sh](../../scripts/set_env.sh) from the repository root. Both B0 and B1 use the same persistent Python overlay at `../.envs/kvcompress-host`. Only `run` selects the activation mode. See [wheel installation](../usage/installation.md) for deployment without this checkout.

## Prerequisites

Use [ascend-host.json](../../requirements/ascend-host.json) for exact versions, commits, wheel names and hashes. Prepare these inputs before installation.

- Linux aarch64 with glibc ≥ 2.34 and a persistent Python 3.11 base. Match `base` and the editable vLLM, vLLM-Ascend and Triton-Ascend checkouts in `sources`. The installer checks these repositories without building or resetting them.
- CANN and ATB matching the lock. Keep CANN `share/info/asc-devkit/version.info`, ATB `latest/version.info`, the SDK's BishengIR compiler and optimizer, and the host vendor setup script. Provide the machine's device driver separately.
- The A2 FLA wheel pinned under `fla` if the matching package is missing. Supply `--fla-wheel`, set `KVCOMPRESS_FLA_WHEEL`, or cache the exact file under `../.cache/fla-npu/`. The installer verifies the wheel SHA-256.

## Install or reuse an overlay

```bash
export KVCOMPRESS_BASE_PYTHON=/path/to/persistent/hust-base/bin/python
FLA_FILE=$("$KVCOMPRESS_BASE_PYTHON" -c 'import json; print(json.load(open("requirements/ascend-host.json"))["fla"]["filename"])')
scripts/set_env.sh install b1 \
  --cann-env /path/to/Ascend/cann-9.1.0/set_env.sh \
  --atb-env /path/to/Ascend/nnal/atb/set_env.sh \
  --fla-wheel "/path/to/wheels/$FLA_FILE"
scripts/set_env.sh check b1
```

Replace sample paths with actual files, retaining the locked wheel filename. Omit the SDK flags if the matching scripts are already under `../.envs/kvcompress-toolchain/Ascend`. Without `KVCOMPRESS_BASE_PYTHON` the [installer](../../scripts/env/install_b1.py) uses its current interpreter for a new target or the recorded base for an existing target.

The venv inherits the base via `--system-site-packages`. Installation adds locked overlay packages and refreshes the editable plugin with `--no-deps --no-build-isolation`. Keep the base, SDK and source paths available. For another target, export `KVCOMPRESS_HOST_ENV` consistently or use `--prefix`. To reuse a matching overlay offline, pass `--seed-env /path/to/overlay` with a fresh target on the same base. Use `check b1` with the same flags to preflight the seed.

TP auto-calibration uses the [calibration extra](../../pyproject.toml). If Accelerate is missing and its other dependencies are present, install it in the overlay.

```bash
scripts/set_env.sh run b0 -- python -m pip install --no-deps 'accelerate>=1.10,<2'
```

## Validate before serving

```bash
scripts/set_env.sh check b1
scripts/set_env.sh run b0 -- python -c 'import sys, triton, triton.backends.ascend; print(sys.executable, triton.__file__)'
scripts/set_env.sh run b0 -- vllm-hust-ext extension validate org.vllm-hust.ascend-kvcompress
```

`check` validates versions, source locations and SDK identity without installing. Inspect `kvcompress-host.json` for the resolved paths, source revisions and tracked changes. Review `dependency-check.txt` for the full `pip check` report, including inherited gaps.

If `triton.backends.ascend` is missing, inspect `triton.__file__`. Invoking the interpreter directly can select a generic Triton installation. The [launcher](../../scripts/env/ascend_env.sh) resets inherited paths, loads CANN/ATB with the PyTorch ABI and gives the locked Triton source priority. Overrides are `KVCOMPRESS_CANN_ENV`, `KVCOMPRESS_ATB_ENV`, `KVCOMPRESS_TRITON_SOURCE` and `KVCOMPRESS_HOST_VENDOR_ENV`.

Only after confirming the driver and an idle allocated NPU, check native operators and run a kernel smoke test.

```bash
scripts/set_env.sh run b0 -- python -c 'import torch, torch_npu, vllm, vllm_ascend, fla_npu.ops.ascendc'
scripts/set_env.sh run b0 -- python tests/run_npu_kernel_smoke.py
```

Continue with [activation](../usage/configuration.md) or [paired evaluation](../benchmark/README.md). Both benchmark arms use the same [fusion cache compatibility wrapper](../../scripts/env/benchmark_host.py).
