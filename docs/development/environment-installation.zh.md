# 固定 HUST 环境

[English](environment-installation.md) | 简体中文 | [文档导航](../README.zh.md)

在仓库根目录使用 [set_env.sh](../../scripts/set_env.sh)。B0 和 B1 共用 `../.envs/kvcompress-host` 下的持久 Python 环境。只有 `run` 区分插件启用状态。无需本仓库源码的部署方式见 [wheel 安装](../usage/installation.zh.md)。

## 安装前提

精确版本、提交、wheel 文件名和校验值以 [ascend-host.json](../../requirements/ascend-host.json) 为准。安装前准备以下条件。

- Linux aarch64、glibc ≥ 2.34 和持久 Python 3.11 基座。基座包与 `base` 匹配，vLLM、vLLM-Ascend 和 Triton-Ascend 的可编辑源码与 `sources` 匹配。安装器只检查这些仓库，不会构建或重置它们。
- 与锁文件匹配的 CANN 和 ATB。保留 CANN 的 `share/info/asc-devkit/version.info`、ATB 的 `latest/version.info`、SDK 的 BishengIR 编译器和优化器，以及宿主 vendor 环境脚本。设备驱动由机器另行提供。
- 缺少匹配包时准备 `fla` 指定的 A2 FLA wheel。使用 `--fla-wheel`、`KVCOMPRESS_FLA_WHEEL`，或按原文件名缓存到 `../.cache/fla-npu/`。安装器会核验 wheel 的 SHA-256。

## 安装或复用环境

```bash
export KVCOMPRESS_BASE_PYTHON=/path/to/persistent/hust-base/bin/python
FLA_FILE=$("$KVCOMPRESS_BASE_PYTHON" -c 'import json; print(json.load(open("requirements/ascend-host.json"))["fla"]["filename"])')
scripts/set_env.sh install b1 \
  --cann-env /path/to/Ascend/cann-9.1.0/set_env.sh \
  --atb-env /path/to/Ascend/nnal/atb/set_env.sh \
  --fla-wheel "/path/to/wheels/$FLA_FILE"
scripts/set_env.sh check b1
```

将示例路径换成实际文件，保留锁文件中的 wheel 文件名。若匹配的 SDK 脚本已在 `../.envs/kvcompress-toolchain/Ascend` 下，可省略 SDK 参数。未设置 `KVCOMPRESS_BASE_PYTHON` 时，[安装器](../../scripts/env/install_b1.py)对新环境使用当前解释器，对已有环境使用记录的基座。

venv 通过 `--system-site-packages` 继承基座。安装器补齐固定的覆盖包，再用 `--no-deps --no-build-isolation` 刷新可编辑插件。请保留基座、SDK 与源码路径。更换目标时统一设置 `KVCOMPRESS_HOST_ENV` 或使用 `--prefix`。离线复用时，在相同基座上指定新目标并加 `--seed-env /path/to/overlay`。可用 `check b1` 和相同参数预检种子环境。

TP 自动校准使用 [calibration 额外依赖](../../pyproject.toml)。若只缺 Accelerate 且已具备其余依赖，可在插件环境中单独安装。

```bash
scripts/set_env.sh run b0 -- python -m pip install --no-deps 'accelerate>=1.10,<2'
```

## 启动前检查

```bash
scripts/set_env.sh check b1
scripts/set_env.sh run b0 -- python -c 'import sys, triton, triton.backends.ascend; print(sys.executable, triton.__file__)'
scripts/set_env.sh run b0 -- vllm-hust-ext extension validate org.vllm-hust.ascend-kvcompress
```

`check` 只检查版本、源码位置与 SDK 身份。查看 `kvcompress-host.json` 核对实际路径、源码提交和已跟踪改动。`dependency-check.txt` 保存完整的 `pip check` 报告，包括从基座继承的依赖缺口。

若缺少 `triton.backends.ascend`，检查 `triton.__file__`。直接调用解释器可能选中普通 Triton。[启动器](../../scripts/env/ascend_env.sh)重置继承路径，按 PyTorch ABI 加载 CANN/ATB，并优先使用锁定的 Triton 源码。可用 `KVCOMPRESS_CANN_ENV`、`KVCOMPRESS_ATB_ENV`、`KVCOMPRESS_TRITON_SOURCE`、`KVCOMPRESS_HOST_VENDOR_ENV` 覆盖路径。

确认驱动可用且已分配空闲 NPU 后，再检查原生算子并运行内核冒烟测试。

```bash
scripts/set_env.sh run b0 -- python -c 'import torch, torch_npu, vllm, vllm_ascend, fla_npu.ops.ascendc'
scripts/set_env.sh run b0 -- python tests/run_npu_kernel_smoke.py
```

下一步见[启用方式](../usage/configuration.zh.md)或[配对评测](../benchmark/README.zh.md)。评测两臂共用同一[编译缓存兼容处理](../../scripts/env/benchmark_host.py)。
