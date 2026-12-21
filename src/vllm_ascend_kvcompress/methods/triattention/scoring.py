# SPDX-License-Identifier: Apache-2.0
"""TriAttention 方法自有的向量化 PyTorch-NPU 评分实现。"""

from __future__ import annotations

import torch

from .stats import DeviceLayerCalibrationStats


# 用对数数量的位置覆盖近处到远处的未来 Query，而不是逐个预测未来 token。
# 这些 offset 是评分采样位置，与实际 decode 步数或保留 token 数无关。
def build_geometric_offsets(maximum: int, device: torch.device) -> torch.Tensor:
    """在 device 上构造 1、2、4……直至 maximum 的几何采样偏移。"""
    if maximum < 1:
        raise ValueError("maximum scoring offset must be positive")
    offsets: list[float] = []
    value = 1
    while value <= maximum:
        offsets.append(float(value))
        value *= 2
    return torch.tensor(offsets, device=device, dtype=torch.float32)


def score_post_rope_keys(
    keys: torch.Tensor,
    stats: DeviceLayerCalibrationStats,
    *,
    round_start: int,
    offsets: torch.Tensor,
    aggregation: str,
    frequency_scale: torch.Tensor | None = None,
    extra_coefficient: torch.Tensor | None = None,
    phase_cos: torch.Tensor | None = None,
    phase_sin: torch.Tensor | None = None,
) -> torch.Tensor:
    """对已应用 RoPE 的 key 评分，不将设备数据传回主机。

    参数：
        keys：缓存 key，形状为 [tokens, kv_heads, head_dim]。
        stats：按 KV 头分组的 query 校准统计。
        round_start：首个未来 query 的绝对语义位置。
        offsets：按几何间隔采样的未来 query 偏移。
        aggregation：对未来偏移使用 mean 或 max 聚合。

    返回：
        形状为 [kv_heads, query_heads_per_kv_head, tokens] 的分数。
    """
    if keys.ndim != 3:
        raise ValueError("keys must have shape [tokens, kv_heads, head_dim]")
    token_count, kv_heads, head_dim = keys.shape
    if head_dim % 2:
        raise ValueError("key head dimension must be even")
    rotary_dim = head_dim if stats.rotary_dim is None else stats.rotary_dim
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("calibration rotary dimension is incompatible with keys")
    freq_count = rotary_dim // 2
    if stats.q_mean_real.shape[0] != kv_heads:
        raise ValueError("calibration KV-head count does not match cache keys")
    if stats.q_mean_real.shape[-1] != freq_count:
        raise ValueError("calibration frequency count does not match cache keys")
    if aggregation not in ("mean", "max"):
        raise ValueError(f"unsupported score aggregation: {aggregation}")
    if rotary_dim < head_dim:
        if stats.q_pass_mean is None:
            raise ValueError("partial-RoPE scoring requires q_pass_mean")
        if stats.q_pass_mean.shape[-1] != head_dim - rotary_dim:
            raise ValueError("q_pass_mean width does not match unrotated keys")
    return _score_post_rope_keys(
        keys,
        stats,
        round_start=round_start,
        offsets=offsets,
        aggregation=aggregation,
        frequency_scale=frequency_scale,
        extra_coefficient=extra_coefficient,
        phase_cos=phase_cos,
        phase_sin=phase_sin,
    )


def _contract_keys(
    key_real: torch.Tensor,
    key_imag: torch.Tensor,
    real_coeff: torch.Tensor,
    imag_coeff: torch.Tensor,
) -> torch.Tensor:
    """把每个 token 的 K 与全部 Query 系数做一次收缩，避免按 Query 头重复读 K。"""
    return torch.einsum("tkf,kqf->kqt", key_real, real_coeff) + torch.einsum(
        "tkf,kqf->kqt", key_imag, imag_coeff
    )


def _phase_coefficients(
    cosine: torch.Tensor,
    sine: torch.Tensor,
    q_real: torch.Tensor,
    q_imag: torch.Tensor,
    frequency_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # product_real * cos - product_imag * sin
    # = kr * (qr cos - qi sin) + ki * (qi cos + qr sin)，再乘 query 侧缩放。
    cosine = cosine.view(1, 1, -1)
    sine = sine.view(1, 1, -1)
    real_coeff = frequency_scale * (q_real * cosine - q_imag * sine)
    imag_coeff = frequency_scale * (q_imag * cosine + q_real * sine)
    return real_coeff, imag_coeff


def _score_post_rope_keys(
    keys: torch.Tensor,
    stats: DeviceLayerCalibrationStats,
    *,
    round_start: int,
    offsets: torch.Tensor,
    aggregation: str,
    frequency_scale: torch.Tensor | None = None,
    extra_coefficient: torch.Tensor | None = None,
    phase_cos: torch.Tensor | None = None,
    phase_sin: torch.Tensor | None = None,
) -> torch.Tensor:
    """用收缩后的 Query 系数给已旋转 K 打分。

    K 只升到 FP32 一次。mean 把未来 offset 收成每个频率一个系数；
    max 仍按 offset 取最大，但每个 offset 只读一遍 K。
    """
    token_count, kv_heads, head_dim = keys.shape
    rotary_dim = head_dim if stats.rotary_dim is None else stats.rotary_dim
    freq_count = rotary_dim // 2
    keys_fp32 = keys.to(dtype=torch.float32)
    rotated = keys_fp32[..., :rotary_dim]
    if stats.rope_style == "interleaved":
        key_real = rotated[..., 0::2]
        key_imag = rotated[..., 1::2]
    else:
        key_real = rotated[..., :freq_count]
        key_imag = rotated[..., freq_count:rotary_dim]
    q_real = stats.q_mean_real
    q_imag = stats.q_mean_imag
    if frequency_scale is None:
        frequency_scale = torch.sqrt(stats.freq_scale_sq)
    if extra_coefficient is None:
        q_mean_abs = torch.sqrt(q_real.square() + q_imag.square() + 1e-8)
        extra_coefficient = stats.q_abs_mean - q_mean_abs

    if aggregation == "mean":
        if phase_cos is None or phase_sin is None:
            phases = (
                offsets.unsqueeze(1) + float(round_start)
            ) * stats.omega.unsqueeze(0)
            phase_cos = torch.cos(phases).mean(dim=0)
            phase_sin = torch.sin(phases).mean(dim=0)
        real_coeff, imag_coeff = _phase_coefficients(
            phase_cos, phase_sin, q_real, q_imag, frequency_scale
        )
        scores = _contract_keys(key_real, key_imag, real_coeff, imag_coeff)
    else:
        scores = torch.full(
            (kv_heads, q_real.shape[1], token_count),
            float("-inf"),
            dtype=torch.float32,
            device=keys.device,
        )
        phases = (offsets.unsqueeze(1) + float(round_start)) * stats.omega.unsqueeze(0)
        for phase in phases.unbind(0):
            real_coeff, imag_coeff = _phase_coefficients(
                torch.cos(phase),
                torch.sin(phase),
                q_real,
                q_imag,
                frequency_scale,
            )
            scores = torch.maximum(
                scores, _contract_keys(key_real, key_imag, real_coeff, imag_coeff)
            )

    key_abs = torch.sqrt(key_real.square() + key_imag.square())
    scores = scores + torch.einsum(
        "tkf,kqf->kqt", key_abs, extra_coefficient * frequency_scale
    )
    if rotary_dim < head_dim:
        scores = scores + torch.einsum(
            "tkd,kqd->kqt", keys_fp32[..., rotary_dim:], stats.q_pass_mean
        )
    return scores


def normalize_head_scores(
    scores: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor
) -> torch.Tensor:
    """沿 token 维度归一化每个已校准 query 头的分数。"""
    denominator = torch.sqrt(variance.clamp_min(1e-6)).unsqueeze(-1)
    return (scores - mean.unsqueeze(-1)) / denominator
