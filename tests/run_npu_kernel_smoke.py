# SPDX-License-Identifier: Apache-2.0
"""手动运行的插件内核 Ascend 正确性与编译冒烟测试。"""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401

from vllm_ascend_kvcompress.methods.triattention.cache import (
    gather_paged_range,
    materialize_kv_disjoint,
    materialize_token_slots,
    token_slots,
)
from vllm_ascend_kvcompress.methods.triattention.kernels import (
    aggregate_normalized_scores,
    prepare_mean_phase_coefficients,
    score_paged_keys_mean_precomputed,
)
from vllm_ascend_kvcompress.methods.triattention.scoring import score_post_rope_keys
from vllm_ascend_kvcompress.methods.triattention.stats import (
    DeviceLayerCalibrationStats,
)
from vllm_ascend_kvcompress.runtime.coordinates import shift_positions


def main() -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)

    positions = torch.tensor([300, 20, 301], device=device, dtype=torch.int64)
    request_indices = torch.tensor([0, 1, 0], device=device, dtype=torch.int64)
    offsets = torch.tensor([172, 0], device=device, dtype=torch.int64)
    shifted = torch.empty_like(positions)
    shift_positions(positions, request_indices, offsets, shifted)
    torch.testing.assert_close(
        shifted.cpu(), torch.tensor([128, 20, 129], dtype=torch.int64)
    )

    block_size = 128
    cpu_cache = torch.arange(4 * block_size * 2 * 8, dtype=torch.float32).view(
        4, block_size, 2, 8
    )
    k_cache = cpu_cache.to(dtype=torch.bfloat16, device=device)
    v_cache = (cpu_cache + 10000).to(dtype=torch.bfloat16, device=device)
    source = torch.tensor([2, 0, 3], device=device, dtype=torch.int64)
    destination = torch.tensor([2], device=device, dtype=torch.int64)
    keep = torch.arange(0, block_size, device=device, dtype=torch.int64) + 1
    expected_k = gather_paged_range(
        k_cache,
        source,
        start=1,
        count=block_size,
        block_size=block_size,
    ).clone()
    expected_v = gather_paged_range(
        v_cache,
        source,
        start=1,
        count=block_size,
        block_size=block_size,
    ).clone()
    k_workspace = torch.empty_like(expected_k)
    v_workspace = torch.empty_like(expected_v)
    # 工作区路径会改写源页，直接拷贝必须在改写前的副本上检查。
    disjoint_k = k_cache.clone()
    disjoint_v = v_cache.clone()
    source_slots = token_slots(source, keep, block_size)
    destination_slots = token_slots(
        destination,
        torch.arange(block_size, device=device, dtype=torch.int64),
        block_size,
    )
    materialize_token_slots(
        k_cache,
        v_cache,
        source_slots,
        destination_slots,
        k_workspace,
        v_workspace,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(k_cache[2].cpu(), expected_k.cpu())
    torch.testing.assert_close(v_cache[2].cpu(), expected_v.cpu())

    # 块 1 不在源页表中，用来检查服务路径的直接拷贝，而不是经工作区的重叠安全路径。
    private_slots = token_slots(
        torch.tensor([1], device=device, dtype=torch.int64),
        torch.arange(block_size, device=device, dtype=torch.int64),
        block_size,
    )
    assert materialize_kv_disjoint(disjoint_k, disjoint_v, source_slots, private_slots)
    torch.npu.synchronize()
    torch.testing.assert_close(disjoint_k[1].cpu(), expected_k.cpu())
    torch.testing.assert_close(disjoint_v[1].cpu(), expected_v.cpu())
    torch.testing.assert_close(k_cache[2].cpu(), expected_k.cpu())

    score_cache = (
        torch.linspace(-1.0, 1.0, 3 * block_size * 2 * 8, dtype=torch.float32)
        .view(3, block_size, 2, 8)
        .to(dtype=torch.bfloat16, device=device)
    )
    score_source = torch.tensor([2, 0], device=device, dtype=torch.int64)
    q_real = torch.linspace(0.1, 0.8, 16, device=device).view(2, 2, 4)
    q_imag = torch.linspace(-0.4, 0.3, 16, device=device).view(2, 2, 4)
    q_abs = torch.sqrt(q_real.square() + q_imag.square()) + 0.2
    frequency_scale = torch.linspace(0.8, 1.2, 16, device=device).view(2, 2, 4)
    omega = torch.tensor([1.0, 0.1, 0.01, 0.001], device=device)
    future_offsets = torch.tensor([1.0, 2.0, 4.0], device=device)
    extra_coefficient = q_abs - torch.sqrt(q_real.square() + q_imag.square() + 1e-8)
    output = torch.empty((2, 2, 256), dtype=torch.float32, device=device)
    keys = gather_paged_range(
        score_cache,
        score_source,
        start=0,
        count=256,
        block_size=block_size,
    )
    stats = DeviceLayerCalibrationStats(
        q_mean_real=q_real,
        q_mean_imag=q_imag,
        q_abs_mean=q_abs,
        freq_scale_sq=frequency_scale.square(),
        omega=omega,
        rope_style="half",
    )
    expected_scores = score_post_rope_keys(
        keys,
        stats,
        round_start=300,
        offsets=future_offsets,
        aggregation="mean",
    )
    layer_count = 3
    layer_omega = omega.unsqueeze(0).expand(layer_count, -1).contiguous()
    offset_cos = torch.cos(future_offsets.unsqueeze(1) * omega).mean(dim=0)
    offset_sin = torch.sin(future_offsets.unsqueeze(1) * omega).mean(dim=0)
    layer_offset_cos = offset_cos.unsqueeze(0).expand(layer_count, -1).contiguous()
    layer_offset_sin = offset_sin.unsqueeze(0).expand(layer_count, -1).contiguous()
    phase_cos = torch.empty_like(layer_omega)
    phase_sin = torch.empty_like(layer_omega)
    assert prepare_mean_phase_coefficients(
        layer_omega,
        layer_offset_cos,
        layer_offset_sin,
        300,
        phase_cos,
        phase_sin,
    )
    precomputed_output = output
    assert score_paged_keys_mean_precomputed(
        score_cache,
        score_source,
        q_real,
        q_imag,
        frequency_scale,
        extra_coefficient,
        phase_cos[1],
        phase_sin[1],
        256,
        precomputed_output,
        block_size,
        "half",
        implementation="legacy",
    )
    gqa_output = torch.empty_like(precomputed_output)
    assert score_paged_keys_mean_precomputed(
        score_cache,
        score_source,
        q_real,
        q_imag,
        frequency_scale,
        extra_coefficient,
        phase_cos[1],
        phase_sin[1],
        256,
        gqa_output,
        block_size,
        "half",
        implementation="gqa",
    )
    torch.npu.synchronize()
    torch.testing.assert_close(
        precomputed_output.cpu(), expected_scores.cpu(), rtol=2e-3, atol=2e-3
    )
    torch.testing.assert_close(
        gqa_output.cpu(), expected_scores.cpu(), rtol=2e-3, atol=2e-3
    )

    # Qwen3.5 仅旋转每个 key 的前一部分，
    # 融合路径必须计入其余维度的直接 Q·K 贡献。
    partial_q_real = q_real[..., :2].contiguous()
    partial_q_imag = q_imag[..., :2].contiguous()
    partial_q_abs = q_abs[..., :2].contiguous()
    partial_frequency_scale = frequency_scale[..., :2].contiguous()
    partial_extra = extra_coefficient[..., :2].contiguous()
    q_pass_mean = torch.linspace(-0.3, 0.5, 16, device=device).view(2, 2, 4)
    partial_stats = DeviceLayerCalibrationStats(
        q_mean_real=partial_q_real,
        q_mean_imag=partial_q_imag,
        q_abs_mean=partial_q_abs,
        freq_scale_sq=partial_frequency_scale.square(),
        omega=omega[:2].contiguous(),
        rope_style="half",
        rotary_dim=4,
        q_pass_mean=q_pass_mean,
    )
    partial_expected = score_post_rope_keys(
        keys,
        partial_stats,
        round_start=300,
        offsets=future_offsets,
        aggregation="mean",
    )
    partial_output = torch.empty_like(output)
    assert score_paged_keys_mean_precomputed(
        score_cache,
        score_source,
        partial_q_real,
        partial_q_imag,
        partial_frequency_scale,
        partial_extra,
        phase_cos[1, :2],
        phase_sin[1, :2],
        256,
        partial_output,
        block_size,
        "half",
        q_pass_mean=q_pass_mean,
        rotary_dim=4,
        implementation="gqa",
    )
    torch.npu.synchronize()
    torch.testing.assert_close(
        partial_output.cpu(), partial_expected.cpu(), rtol=2e-3, atol=2e-3
    )

    head_mean = output.mean(dim=-1)
    head_variance = output.var(dim=-1, correction=0)
    aggregate = torch.empty(256, dtype=torch.float32, device=device)
    assert aggregate_normalized_scores(
        output,
        head_mean,
        head_variance,
        aggregate,
        256,
        layer_aggregation="mean",
        first_layer=True,
    )
    expected_aggregate = (
        (output - head_mean.unsqueeze(-1))
        * torch.rsqrt(head_variance.unsqueeze(-1) + 1e-6)
    ).amax(dim=(0, 1))
    torch.npu.synchronize()
    torch.testing.assert_close(
        aggregate.cpu(), expected_aggregate.cpu(), rtol=2e-3, atol=2e-3
    )
    print("Ascend kernel smoke: PASS")


if __name__ == "__main__":
    main()
