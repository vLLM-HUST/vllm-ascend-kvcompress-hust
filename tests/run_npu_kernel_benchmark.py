# SPDX-License-Identifier: Apache-2.0
"""手动运行的 Ascend 专用压缩内核微基准。"""

from __future__ import annotations

import time

import torch
import torch_npu  # noqa: F401

from vllm_ascend_kvcompress.methods.triattention.cache import (
    gather_paged_range,
    materialize_kv_disjoint,
    materialize_selected_tokens,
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


def elapsed_ms(function, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        function()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        function()
    torch.npu.synchronize()
    return (time.perf_counter() - started) * 1000 / iterations


def main() -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    block_size = 128
    num_tokens = 2176
    budget = 2048
    kv_heads = 8
    queries_per_kv = 5
    head_dim = 128
    source_block_count = (num_tokens + block_size - 1) // block_size
    destination_block_count = budget // block_size
    # 源页后面留出私有目的页，直接拷贝才对应服务端不相交的块表。
    num_blocks = source_block_count + destination_block_count

    k_cache = torch.randn(
        num_blocks,
        block_size,
        kv_heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    v_cache = torch.randn_like(k_cache)
    source = torch.arange(
        (num_tokens + block_size - 1) // block_size,
        device=device,
        dtype=torch.int64,
    )
    destination = source[: budget // block_size]
    keep = torch.arange(budget, device=device, dtype=torch.int64) + (
        num_tokens - budget
    )
    k_workspace = torch.empty(
        budget, kv_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    v_workspace = torch.empty_like(k_workspace)

    def generic_copy() -> None:
        materialize_selected_tokens(
            k_cache, v_cache, source, destination, keep, block_size
        )

    source_slots = token_slots(source, keep, block_size)
    destination_slots = token_slots(
        destination,
        torch.arange(budget, device=device, dtype=torch.int64),
        block_size,
    )

    def kernel_copy() -> None:
        materialize_token_slots(
            k_cache,
            v_cache,
            source_slots,
            destination_slots,
            k_workspace,
            v_workspace,
        )

    private_slots = token_slots(
        torch.arange(
            source_block_count,
            source_block_count + destination_block_count,
            device=device,
            dtype=torch.int64,
        ),
        torch.arange(budget, device=device, dtype=torch.int64),
        block_size,
    )

    def disjoint_copy() -> None:
        assert materialize_kv_disjoint(k_cache, v_cache, source_slots, private_slots)

    generic_copy_ms = elapsed_ms(generic_copy, 2, 10)
    kernel_copy_ms = elapsed_ms(kernel_copy, 2, 10)
    disjoint_copy_ms = elapsed_ms(disjoint_copy, 2, 10)

    frequency_count = head_dim // 2
    q_shape = (kv_heads, queries_per_kv, frequency_count)
    q_real = torch.randn(q_shape, device=device)
    q_imag = torch.randn(q_shape, device=device)
    q_abs = torch.sqrt(q_real.square() + q_imag.square()) + 0.2
    frequency_scale = torch.ones(q_shape, device=device)
    omega = torch.logspace(0, -4, frequency_count, device=device)
    offsets = torch.tensor(
        [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048],
        device=device,
        dtype=torch.float32,
    )
    extra_coefficient = q_abs - torch.sqrt(q_real.square() + q_imag.square() + 1e-8)
    output = torch.empty(
        kv_heads, queries_per_kv, num_tokens, device=device, dtype=torch.float32
    )
    stats = DeviceLayerCalibrationStats(
        q_mean_real=q_real,
        q_mean_imag=q_imag,
        q_abs_mean=q_abs,
        freq_scale_sq=frequency_scale.square(),
        omega=omega,
        rope_style="half",
    )

    def generic_score() -> None:
        keys = gather_paged_range(
            k_cache,
            source,
            start=0,
            count=num_tokens,
            block_size=block_size,
        )
        score_post_rope_keys(
            keys,
            stats,
            round_start=8192,
            offsets=offsets,
            aggregation="mean",
        )

    generic_score_ms = elapsed_ms(generic_score, 2, 5)

    # Qwen2.5-14B 有 48 个注意力层；已验证的默认采样步长为 8，
    # 每次压缩事务对其中均匀分布的六层评分。
    sampled_layers = 6
    layer_omega = omega.unsqueeze(0).expand(sampled_layers, -1).contiguous()
    layer_offset_cos = (
        torch.cos(offsets.unsqueeze(1) * omega)
        .mean(dim=0)
        .unsqueeze(0)
        .expand(sampled_layers, -1)
        .contiguous()
    )
    layer_offset_sin = (
        torch.sin(offsets.unsqueeze(1) * omega)
        .mean(dim=0)
        .unsqueeze(0)
        .expand(sampled_layers, -1)
        .contiguous()
    )
    layer_phase_cos = torch.empty_like(layer_omega)
    layer_phase_sin = torch.empty_like(layer_omega)

    def phase_prepare() -> None:
        prepare_mean_phase_coefficients(
            layer_omega,
            layer_offset_cos,
            layer_offset_sin,
            8192,
            layer_phase_cos,
            layer_phase_sin,
        )

    phase_prepare()

    legacy_output = torch.empty_like(output)

    def precomputed_score() -> None:
        score_paged_keys_mean_precomputed(
            k_cache,
            source,
            q_real,
            q_imag,
            frequency_scale,
            extra_coefficient,
            layer_phase_cos[0],
            layer_phase_sin[0],
            num_tokens,
            output,
            block_size,
            "half",
            implementation="gqa",
        )

    def legacy_score() -> None:
        score_paged_keys_mean_precomputed(
            k_cache,
            source,
            q_real,
            q_imag,
            frequency_scale,
            extra_coefficient,
            layer_phase_cos[0],
            layer_phase_sin[0],
            num_tokens,
            legacy_output,
            block_size,
            "half",
            implementation="legacy",
        )

    phase_prepare_ms = elapsed_ms(phase_prepare, 5, 50)
    precomputed_score_ms = elapsed_ms(precomputed_score, 2, 10)
    legacy_score_ms = elapsed_ms(legacy_score, 2, 10)

    head_mean = output.mean(dim=-1)
    head_variance = output.var(dim=-1, correction=0)
    aggregate = torch.empty(num_tokens, device=device, dtype=torch.float32)

    def generic_aggregate() -> None:
        normalized = (output - head_mean.unsqueeze(-1)) * torch.rsqrt(
            head_variance.unsqueeze(-1) + 1e-6
        )
        torch.amax(normalized, dim=(0, 1), out=aggregate)

    def kernel_aggregate() -> None:
        aggregate_normalized_scores(
            output,
            head_mean,
            head_variance,
            aggregate,
            num_tokens,
            layer_aggregation="mean",
            first_layer=True,
        )

    generic_aggregate_ms = elapsed_ms(generic_aggregate, 5, 50)
    kernel_aggregate_ms = elapsed_ms(kernel_aggregate, 5, 50)

    positions = torch.arange(4096, device=device, dtype=torch.int64)
    request_indices = torch.arange(4096, device=device, dtype=torch.int64) % 16
    request_offsets = torch.arange(16, device=device, dtype=torch.int64) * 128
    physical_positions = torch.empty_like(positions)

    def generic_shift() -> None:
        torch.sub(
            positions,
            request_offsets.index_select(0, request_indices),
            out=physical_positions,
        )

    def kernel_shift() -> None:
        shift_positions(
            positions,
            request_indices,
            request_offsets,
            physical_positions,
        )

    generic_shift_ms = elapsed_ms(generic_shift, 5, 100)
    kernel_shift_ms = elapsed_ms(kernel_shift, 5, 100)

    print(
        f"copy generic={generic_copy_ms:.3f}ms workspace={kernel_copy_ms:.3f}ms "
        f"disjoint={disjoint_copy_ms:.3f}ms "
        f"disjoint_vs_workspace={kernel_copy_ms / disjoint_copy_ms:.2f}x"
    )
    print(
        f"score generic={generic_score_ms:.3f}ms gqa={precomputed_score_ms:.3f}ms "
        f"legacy={legacy_score_ms:.3f}ms "
        f"gqa_vs_legacy={legacy_score_ms / precomputed_score_ms:.2f}x"
    )
    print(
        f"score precomputed={precomputed_score_ms:.3f}ms "
        f"phase6={phase_prepare_ms:.3f}ms "
        f"amortized={precomputed_score_ms + phase_prepare_ms / sampled_layers:.3f}ms"
    )
    print(
        f"aggregate generic={generic_aggregate_ms:.3f}ms "
        f"kernel={kernel_aggregate_ms:.3f}ms "
        f"speedup={generic_aggregate_ms / kernel_aggregate_ms:.2f}x"
    )
    print(
        f"offset generic={generic_shift_ms:.3f}ms kernel={kernel_shift_ms:.3f}ms "
        f"speedup={generic_shift_ms / kernel_shift_ms:.2f}x"
    )


if __name__ == "__main__":
    main()
