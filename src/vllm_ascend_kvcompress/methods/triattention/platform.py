# SPDX-License-Identifier: Apache-2.0
"""识别当前设备与可选依赖，并决定评分/搬运用哪套算子。"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import distributions
from typing import Any

import torch

logger = logging.getLogger("vllm_ascend_kvcompress.platform")

OPERATORS = ("auto", "torch", "torch_npu", "triton")
_ENV = "KVCOMPRESS_OPERATOR_BACKEND"
_ascend_runtime_ok: bool | None = None


@dataclass(frozen=True)
class PlatformInfo:
    """一次探测结果。算子选择只依赖这些事实，不导入 vLLM runner。"""

    device_type: str
    torch_npu: bool
    vllm_ascend: bool
    triton: bool
    triton_ascend: bool

    def summary(self) -> str:
        return (
            f"device={self.device_type} torch_npu={int(self.torch_npu)} "
            f"vllm_ascend={int(self.vllm_ascend)} triton={int(self.triton)} "
            f"triton_ascend={int(self.triton_ascend)}"
        )


def _distribution_names() -> set[str]:
    names: set[str] = set()
    for dist in distributions():
        name = dist.metadata.get("Name")
        if name:
            names.add(name.lower().replace("_", "-"))
    return names


@lru_cache(maxsize=1)
def dependency_flags() -> tuple[bool, bool, bool, bool]:
    """返回 torch_npu、vllm_ascend、triton 可导入、triton-ascend 发行包。"""
    names = _distribution_names()
    torch_npu = "torch-npu" in names
    vllm_ascend = "vllm-ascend" in names
    triton_ascend = "triton-ascend" in names
    triton = False
    if "triton" in names or triton_ascend:
        try:
            import triton as triton_module

            triton = hasattr(triton_module, "jit")
        except Exception:
            triton = False
    return torch_npu, vllm_ascend, triton, triton_ascend


def detect_platform(device: torch.device | None = None) -> PlatformInfo:
    torch_npu, vllm_ascend, triton, triton_ascend = dependency_flags()
    if device is None:
        kind = "cpu"
    else:
        kind = device.type if device.type in {"npu", "cuda", "cpu"} else "cpu"
    return PlatformInfo(
        device_type=kind,
        torch_npu=torch_npu,
        vllm_ascend=vllm_ascend,
        triton=triton,
        triton_ascend=triton_ascend,
    )


def requested_operator(configured: str) -> str:
    raw = os.environ.get(_ENV)
    if raw is not None and raw.strip():
        value = raw.strip().lower()
        if value in OPERATORS:
            return value
        logger.warning("ignoring invalid %s=%s", _ENV, raw)
    return configured


def resolve_operator(configured: str, platform: PlatformInfo) -> tuple[str, str]:
    """返回实际算子名，以及相对请求值的说明。

    ``auto`` 在 NPU 上优先 Triton-Ascend，否则用 torch_npu 路径；
    在 CUDA 上优先 NVIDIA Triton，否则用 PyTorch。显式请求不可用时退回
    同一设备上能跑的路径，而不是在导入阶段失败。
    """
    requested = requested_operator(configured)
    if requested not in OPERATORS:
        requested = "auto"
    resolved = _auto_operator(platform) if requested == "auto" else requested
    note = requested
    if resolved == "triton" and not _triton_for(platform):
        resolved = _torch_operator(platform)
        note = f"{requested}->fallback"
    elif resolved == "torch_npu" and platform.device_type != "npu":
        resolved = "torch"
        note = f"{requested}->torch"
    elif resolved == "torch":
        note = requested
    return resolved, note


def _torch_operator(platform: PlatformInfo) -> str:
    return "torch_npu" if platform.device_type == "npu" else "torch"


def _triton_for(platform: PlatformInfo) -> bool:
    if not platform.triton:
        return False
    if platform.device_type == "npu":
        return platform.triton_ascend and _ascend_runtime_ok is not False
    return platform.device_type == "cuda"


def _auto_operator(platform: PlatformInfo) -> str:
    if _triton_for(platform):
        return "triton"
    return _torch_operator(platform)


def prepare_triton_ascend_runtime(prepare: Any) -> bool:
    """仅在确实要走 Triton-Ascend 时加载 Gluon 兼容模块。"""
    global _ascend_runtime_ok
    _, _, _, triton_ascend = dependency_flags()
    if not triton_ascend:
        _ascend_runtime_ok = False
        return False
    try:
        prepare()
    except Exception:
        logger.warning(
            "Triton-Ascend runtime is incomplete; KV compress will use torch_npu",
            exc_info=True,
        )
        _ascend_runtime_ok = False
        return False
    _ascend_runtime_ok = True
    return True
