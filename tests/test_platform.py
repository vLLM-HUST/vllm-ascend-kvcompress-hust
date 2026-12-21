# SPDX-License-Identifier: Apache-2.0

import pytest

from vllm_ascend_kvcompress.methods.triattention.platform import (
    PlatformInfo,
    resolve_operator,
)


def _info(
    device: str,
    *,
    triton: bool = False,
    triton_ascend: bool = False,
) -> PlatformInfo:
    return PlatformInfo(
        device_type=device,
        torch_npu=device == "npu",
        vllm_ascend=device == "npu",
        triton=triton,
        triton_ascend=triton_ascend,
    )


@pytest.mark.parametrize(
    ("device", "triton", "triton_ascend", "expected"),
    [
        ("npu", True, True, "triton"),
        ("npu", False, False, "torch_npu"),
        ("npu", True, False, "torch_npu"),
        ("cuda", True, False, "triton"),
        ("cuda", False, False, "torch"),
        ("cpu", False, False, "torch"),
    ],
)
def test_auto_operator_follows_device_and_triton(
    device: str, triton: bool, triton_ascend: bool, expected: str, monkeypatch
) -> None:
    monkeypatch.delenv("KVCOMPRESS_OPERATOR_BACKEND", raising=False)
    resolved, _note = resolve_operator(
        "auto", _info(device, triton=triton, triton_ascend=triton_ascend)
    )
    assert resolved == expected


def test_explicit_triton_falls_back_when_unavailable(monkeypatch) -> None:
    monkeypatch.delenv("KVCOMPRESS_OPERATOR_BACKEND", raising=False)
    resolved, note = resolve_operator("triton", _info("npu"))
    assert resolved == "torch_npu"
    assert "fallback" in note
    resolved, note = resolve_operator("triton", _info("cuda"))
    assert resolved == "torch"
    assert "fallback" in note


def test_torch_npu_on_cuda_uses_torch(monkeypatch) -> None:
    monkeypatch.delenv("KVCOMPRESS_OPERATOR_BACKEND", raising=False)
    resolved, note = resolve_operator("torch_npu", _info("cuda", triton=True))
    assert resolved == "torch"
    assert note == "torch_npu->torch"


def test_environment_overrides_config(monkeypatch) -> None:
    monkeypatch.setenv("KVCOMPRESS_OPERATOR_BACKEND", "torch")
    resolved, _note = resolve_operator(
        "auto", _info("npu", triton=True, triton_ascend=True)
    )
    assert resolved == "torch"


def test_invalid_environment_is_ignored(monkeypatch) -> None:
    monkeypatch.setenv("KVCOMPRESS_OPERATOR_BACKEND", "cuda")
    resolved, _note = resolve_operator(
        "torch", _info("npu", triton=True, triton_ascend=True)
    )
    assert resolved == "torch"
