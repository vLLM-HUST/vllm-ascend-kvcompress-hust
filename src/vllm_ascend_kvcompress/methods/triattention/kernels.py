# SPDX-License-Identifier: Apache-2.0
"""TriAttention 热路径使用的 Ascend Triton 内核。"""

from __future__ import annotations

import os

import torch

# 本文件含三类热路径：位置偏移、mean 模式分页评分、标准化与聚合。
# 前者当前用 torch 算子；后两者是 Triton-Ascend kernel，
# CPU 调用返回 False 供上层回退。
# 装饰器替身仅允许 CPU 环境导入源码，不是 NPU 执行实现；NPU 缺 Triton 会显式报错。
try:
    import triton
    import triton.language as tl
except (ImportError, ModuleNotFoundError):
    # 静态清单发现及纯 CPU 校验不得导入加速器工具链。
    # 下方 NPU 调用在依赖缺失时仍会报错。
    class _UnavailableTriton:
        @staticmethod
        def jit(function=None, **kwargs):
            del kwargs

            def decorate(candidate):
                return candidate

            return decorate(function) if function is not None else decorate

    class _UnavailableLanguage:
        constexpr = object()

    triton = _UnavailableTriton()  # type: ignore[assignment]
    tl = _UnavailableLanguage()  # type: ignore[assignment]


def _triton_available() -> bool:
    return hasattr(triton, "cdiv") and hasattr(triton, "next_power_of_2")


def _triton_device(device: torch.device) -> bool:
    return device.type in {"npu", "cuda"}


def _env_choice(name: str, default: str, choices: set[str]) -> str:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    return value if value in choices else default


# GQA 融合核把同一 KV 头的全部 Query 头放进一个程序，K 只读一次。
# 超过这些上限时退回按 Query 头展开的旧核，避免寄存器和编译体过大。
_GQA_MAX_QUERIES = 16
_GQA_MAX_FREQUENCIES = 128
_GQA_MAX_PASS = 256
_COPY_MAX_WIDTH = 2048


@triton.jit(do_not_specialize=["round_start", "num_values"])
def _prepare_mean_phase_kernel(
    omega_ptr,
    offset_cos_mean_ptr,
    offset_sin_mean_ptr,
    phase_cos_ptr,
    phase_sin_ptr,
    round_start,
    num_values,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_values
    omega = tl.load(omega_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    offset_cos = tl.load(offset_cos_mean_ptr + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    offset_sin = tl.load(offset_sin_mean_ptr + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    phase = round_start * omega
    round_cos = tl.cos(phase)
    round_sin = tl.sin(phase)
    tl.store(
        phase_cos_ptr + offsets,
        round_cos * offset_cos - round_sin * offset_sin,
        mask=mask,
    )
    tl.store(
        phase_sin_ptr + offsets,
        round_sin * offset_cos + round_cos * offset_sin,
        mask=mask,
    )


def prepare_mean_phase_coefficients(
    omega: torch.Tensor,
    offset_cos_mean: torch.Tensor,
    offset_sin_mean: torch.Tensor,
    round_start: int,
    phase_cos: torch.Tensor,
    phase_sin: torch.Tensor,
) -> bool:
    """为每层、每个频率预计算一个平均偏移 RoPE 系数。

    评分网格为每个 query 头与 token 分块启动一个程序，若在其中计算
    三角函数，会重复相同工作数千次。此小型内核改为对每个采样层与
    频率组合只计算一次。
    """
    if not _triton_device(omega.device):
        return False
    if not _triton_available():
        raise RuntimeError("triton is unavailable or failed to import")
    if not (
        omega.shape
        == offset_cos_mean.shape
        == offset_sin_mean.shape
        == phase_cos.shape
        == phase_sin.shape
    ):
        raise ValueError("phase coefficient tensors must have matching shapes")
    num_values = omega.numel()
    # 每个程序处理最多 256 个系数，尾部用 mask 屏蔽越界项。
    # 网格只覆盖 layer×frequency，不随 Query 头数和 token 数重复计算三角函数。
    _prepare_mean_phase_kernel[(triton.cdiv(num_values, 256),)](
        omega,
        offset_cos_mean,
        offset_sin_mean,
        phase_cos,
        phase_sin,
        round_start,
        num_values,
        BLOCK=256,
    )
    return True


@triton.jit(do_not_specialize=["num_tokens"])
def _score_paged_keys_mean_kernel(
    k_cache_ptr,
    source_block_ids_ptr,
    q_real_ptr,
    q_imag_ptr,
    q_pass_ptr,
    frequency_scale_ptr,
    extra_coefficient_ptr,
    phase_cos_ptr,
    phase_sin_ptr,
    output_ptr,
    num_tokens,
    queries_per_kv,
    frequency_count,
    cache_block_stride,
    cache_token_stride,
    cache_head_stride,
    output_head_stride,
    BLOCK_SIZE: tl.constexpr,
    ROPE_STYLE: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    PASS_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    # 二维 grid：[本地 Query 头,token tile]；query_head/queries_per_kv 定位 KV 头。
    # 直接按块表读取已旋转 K，避免先 gather 整段 cache 到临时张量。
    # 统计按 [KV 头,Query 组,frequency] 连续排布，故可把前两维视为 query_head。
    query_head = tl.program_id(0)
    token_offsets = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    frequency_offsets = tl.arange(0, BLOCK_F)
    token_mask = token_offsets < num_tokens
    frequency_mask = frequency_offsets < frequency_count

    kv_head = query_head // queries_per_kv
    stat_base = query_head * frequency_count
    q_real = tl.load(
        q_real_ptr + stat_base + frequency_offsets,
        mask=frequency_mask,
        other=0.0,
    ).to(tl.float32)
    q_imag = tl.load(
        q_imag_ptr + stat_base + frequency_offsets,
        mask=frequency_mask,
        other=0.0,
    ).to(tl.float32)
    scale = tl.load(
        frequency_scale_ptr + stat_base + frequency_offsets,
        mask=frequency_mask,
        other=0.0,
    ).to(tl.float32)
    extra_coefficient = tl.load(
        extra_coefficient_ptr + stat_base + frequency_offsets,
        mask=frequency_mask,
        other=0.0,
    ).to(tl.float32)
    cosine = tl.load(
        phase_cos_ptr + frequency_offsets,
        mask=frequency_mask,
        other=0.0,
    ).to(tl.float32)
    sine = tl.load(
        phase_sin_ptr + frequency_offsets,
        mask=frequency_mask,
        other=0.0,
    ).to(tl.float32)

    # 页编号来自 source_block_ids；cache_base 使用实际页/槽/头 stride。
    # 最后一维已由 provider 验证连续，所以频率维可直接加元素下标，支持页间 padding。
    block_offsets = token_offsets // BLOCK_SIZE
    within_blocks = token_offsets - block_offsets * BLOCK_SIZE
    block_ids = tl.load(source_block_ids_ptr + block_offsets, mask=token_mask)
    cache_base = (
        block_ids[:, None] * cache_block_stride
        + within_blocks[:, None] * cache_token_stride
        + kv_head * cache_head_stride
    )
    if ROPE_STYLE == 0:
        real_dimensions = frequency_offsets[None, :] * 2
        imag_dimensions = real_dimensions + 1
    else:
        real_dimensions = frequency_offsets[None, :]
        imag_dimensions = real_dimensions + frequency_count
    matrix_mask = token_mask[:, None] & frequency_mask[None, :]
    key_real = tl.load(
        k_cache_ptr + cache_base + real_dimensions,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)
    key_imag = tl.load(
        k_cache_ptr + cache_base + imag_dimensions,
        mask=matrix_mask,
        other=0.0,
    ).to(tl.float32)
    product_real = q_real[None, :] * key_real + q_imag[None, :] * key_imag
    product_imag = q_imag[None, :] * key_real - q_real[None, :] * key_imag
    base_score = tl.sum(
        scale[None, :]
        * (product_real * cosine[None, :] - product_imag * sine[None, :]),
        axis=1,
    )
    key_abs = tl.sqrt(key_real * key_real + key_imag * key_imag)
    extra = tl.sum(key_abs * extra_coefficient[None, :] * scale[None, :], axis=1)
    score = base_score + extra
    # partial RoPE 的非旋转部分直接加 E[Q_pass]·K_pass，无相位项。
    # PASS_DIM 是编译期常量，完整 RoPE 不会执行这段载入与点积。
    if PASS_DIM > 0:
        pass_offsets = tl.arange(0, BLOCK_P)
        pass_mask = pass_offsets < PASS_DIM
        q_pass = tl.load(
            q_pass_ptr + query_head * PASS_DIM + pass_offsets,
            mask=pass_mask,
            other=0.0,
        ).to(tl.float32)
        key_pass = tl.load(
            k_cache_ptr + cache_base + ROTARY_DIM + pass_offsets[None, :],
            mask=token_mask[:, None] & pass_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        score += tl.sum(key_pass * q_pass[None, :], axis=1)
    tl.store(
        output_ptr + query_head * output_head_stride + token_offsets,
        score,
        mask=token_mask,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _score_paged_keys_mean_gqa_kernel(
    k_cache_ptr,
    source_block_ids_ptr,
    q_real_ptr,
    q_imag_ptr,
    q_pass_ptr,
    frequency_scale_ptr,
    extra_coefficient_ptr,
    phase_cos_ptr,
    phase_sin_ptr,
    output_ptr,
    num_tokens,
    frequency_count,
    cache_block_stride,
    cache_token_stride,
    cache_head_stride,
    output_head_stride,
    BLOCK_SIZE: tl.constexpr,
    ROPE_STYLE: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    PASS_DIM: tl.constexpr,
    QUERIES_PER_KV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_F: tl.constexpr,
    PASS_CHUNK: tl.constexpr,
):
    # 一个程序负责一个本地 KV 头的一块 token。旋转后的 K 只从 HBM 读取一次，
    # 再套到该头对应的全部 Query 统计上。直通维按块读取，同样不随 Query 头重复。
    kv_head = tl.program_id(0)
    token_offsets = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    frequency_offsets = tl.arange(0, BLOCK_F)
    token_mask = token_offsets < num_tokens
    frequency_mask = frequency_offsets < frequency_count
    cosine = tl.load(
        phase_cos_ptr + frequency_offsets, mask=frequency_mask, other=0.0
    ).to(tl.float32)
    sine = tl.load(
        phase_sin_ptr + frequency_offsets, mask=frequency_mask, other=0.0
    ).to(tl.float32)

    block_offsets = token_offsets // BLOCK_SIZE
    within_blocks = token_offsets - block_offsets * BLOCK_SIZE
    block_ids = tl.load(source_block_ids_ptr + block_offsets, mask=token_mask, other=0)
    cache_base = (
        block_ids[:, None] * cache_block_stride
        + within_blocks[:, None] * cache_token_stride
        + kv_head * cache_head_stride
    )
    if ROPE_STYLE == 0:
        real_dimensions = frequency_offsets[None, :] * 2
        imag_dimensions = real_dimensions + 1
    else:
        real_dimensions = frequency_offsets[None, :]
        imag_dimensions = real_dimensions + frequency_count
    matrix_mask = token_mask[:, None] & frequency_mask[None, :]
    key_real = tl.load(
        k_cache_ptr + cache_base + real_dimensions, mask=matrix_mask, other=0.0
    ).to(tl.float32)
    key_imag = tl.load(
        k_cache_ptr + cache_base + imag_dimensions, mask=matrix_mask, other=0.0
    ).to(tl.float32)
    key_abs = tl.sqrt(key_real * key_real + key_imag * key_imag)

    for query_offset in tl.static_range(QUERIES_PER_KV):
        query_head = kv_head * QUERIES_PER_KV + query_offset
        stat_base = query_head * frequency_count
        q_real = tl.load(
            q_real_ptr + stat_base + frequency_offsets,
            mask=frequency_mask,
            other=0.0,
        ).to(tl.float32)
        q_imag = tl.load(
            q_imag_ptr + stat_base + frequency_offsets,
            mask=frequency_mask,
            other=0.0,
        ).to(tl.float32)
        scale = tl.load(
            frequency_scale_ptr + stat_base + frequency_offsets,
            mask=frequency_mask,
            other=0.0,
        ).to(tl.float32)
        extra_coefficient = tl.load(
            extra_coefficient_ptr + stat_base + frequency_offsets,
            mask=frequency_mask,
            other=0.0,
        ).to(tl.float32)
        product_real = q_real[None, :] * key_real + q_imag[None, :] * key_imag
        product_imag = q_imag[None, :] * key_real - q_real[None, :] * key_imag
        base_score = tl.sum(
            scale[None, :]
            * (product_real * cosine[None, :] - product_imag * sine[None, :]),
            axis=1,
        )
        extra = tl.sum(key_abs * extra_coefficient[None, :] * scale[None, :], axis=1)
        tl.store(
            output_ptr + query_head * output_head_stride + token_offsets,
            base_score + extra,
            mask=token_mask,
        )

    # 直通维通常比旋转维更宽。K 按块只读一次，再累加到每个 Query 头已写出的分数上。
    if PASS_DIM > 0:
        for chunk in tl.static_range(0, PASS_DIM, PASS_CHUNK):
            pass_offsets = chunk + tl.arange(0, PASS_CHUNK)
            pass_mask = pass_offsets < PASS_DIM
            key_pass = tl.load(
                k_cache_ptr + cache_base + ROTARY_DIM + pass_offsets[None, :],
                mask=token_mask[:, None] & pass_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            for query_offset in tl.static_range(QUERIES_PER_KV):
                query_head = kv_head * QUERIES_PER_KV + query_offset
                q_pass = tl.load(
                    q_pass_ptr + query_head * PASS_DIM + pass_offsets,
                    mask=pass_mask,
                    other=0.0,
                ).to(tl.float32)
                partial = tl.sum(key_pass * q_pass[None, :], axis=1)
                destination = (
                    output_ptr + query_head * output_head_stride + token_offsets
                )
                current = tl.load(destination, mask=token_mask, other=0.0)
                tl.store(destination, current + partial, mask=token_mask)


def _gqa_eligible(queries_per_kv: int, frequency_count: int, pass_dim: int) -> bool:
    return (
        1 <= queries_per_kv <= _GQA_MAX_QUERIES
        and 1 <= frequency_count <= _GQA_MAX_FREQUENCIES
        and 0 <= pass_dim <= _GQA_MAX_PASS
    )


def _resolve_score_kernel(
    requested: str, queries_per_kv: int, frequency_count: int, pass_dim: int
) -> str:
    choice = requested
    if choice == "auto":
        choice = _env_choice(
            "KVCOMPRESS_SCORE_KERNEL", "auto", {"auto", "gqa", "legacy"}
        )
    if choice not in {"auto", "gqa", "legacy"}:
        raise ValueError("score kernel implementation must be auto, gqa, or legacy")
    if choice == "auto":
        return (
            "gqa"
            if _gqa_eligible(queries_per_kv, frequency_count, pass_dim)
            else "legacy"
        )
    if choice == "gqa" and not _gqa_eligible(queries_per_kv, frequency_count, pass_dim):
        raise ValueError(
            "GQA scoring kernel does not support this head or frequency shape"
        )
    return choice


def score_paged_keys_mean_precomputed(
    k_cache: torch.Tensor,
    source_block_ids: torch.Tensor,
    q_real: torch.Tensor,
    q_imag: torch.Tensor,
    frequency_scale: torch.Tensor,
    extra_coefficient: torch.Tensor,
    phase_cos: torch.Tensor,
    phase_sin: torch.Tensor,
    num_tokens: int,
    output: torch.Tensor,
    block_size: int,
    rope_style: str,
    *,
    q_pass_mean: torch.Tensor | None = None,
    rotary_dim: int | None = None,
    implementation: str = "auto",
) -> bool:
    """使用预计算的 query 相位，对全 RoPE 或部分 RoPE 分页 key 评分。

    ``implementation`` 取 ``auto``、``gqa`` 或 ``legacy``。``auto`` 在形状允许时
    使用按 KV 头融合的核，否则使用按 Query 头展开的旧核。环境变量
    ``KVCOMPRESS_SCORE_KERNEL`` 只在 ``auto`` 时生效。
    """
    if not _triton_device(k_cache.device):
        score_paged_keys_mean_precomputed.last_kernel = "cpu"
        return False
    if not _triton_available():
        raise RuntimeError("triton is unavailable or failed to import")
    kv_heads, queries_per_kv, frequency_count = q_real.shape
    effective_rotary_dim = 2 * frequency_count if rotary_dim is None else rotary_dim
    head_dim = k_cache.shape[-1]
    if effective_rotary_dim != 2 * frequency_count or not (
        0 < effective_rotary_dim <= head_dim
    ):
        raise ValueError("rotary_dim must match the calibrated frequency count")
    pass_dim = head_dim - effective_rotary_dim
    if pass_dim:
        if q_pass_mean is None or q_pass_mean.shape != (
            kv_heads,
            queries_per_kv,
            pass_dim,
        ):
            raise ValueError("partial-RoPE scoring requires matching q_pass_mean")
        if not q_pass_mean.is_contiguous():
            raise ValueError("q_pass_mean must be contiguous")
    elif q_pass_mean is not None:
        raise ValueError("full-RoPE scoring must not pass q_pass_mean")
    kernel = _resolve_score_kernel(
        implementation, queries_per_kv, frequency_count, pass_dim
    )
    block_frequency = triton.next_power_of_2(frequency_count)
    rope = 0 if rope_style == "interleaved" else 1
    q_pass = q_pass_mean if q_pass_mean is not None else q_real
    if kernel == "gqa":
        # 频率轴或直通维较宽时缩小 token 块，避免单程序同时常驻整行 K。
        block_n = 32 if pass_dim > 64 or frequency_count > 64 else 64
        _score_paged_keys_mean_gqa_kernel[(kv_heads, triton.cdiv(num_tokens, block_n))](
            k_cache,
            source_block_ids,
            q_real,
            q_imag,
            q_pass,
            frequency_scale,
            extra_coefficient,
            phase_cos,
            phase_sin,
            output,
            num_tokens,
            frequency_count,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            output.stride(1),
            BLOCK_SIZE=block_size,
            ROPE_STYLE=rope,
            ROTARY_DIM=effective_rotary_dim,
            PASS_DIM=pass_dim,
            QUERIES_PER_KV=queries_per_kv,
            BLOCK_N=block_n,
            BLOCK_F=block_frequency,
            PASS_CHUNK=64,
        )
    else:
        # 旧核按 Query 头展开，每个头都会重读同一 KV。保留作回退和对照。
        _score_paged_keys_mean_kernel[
            (kv_heads * queries_per_kv, triton.cdiv(num_tokens, 16))
        ](
            k_cache,
            source_block_ids,
            q_real,
            q_imag,
            q_pass,
            frequency_scale,
            extra_coefficient,
            phase_cos,
            phase_sin,
            output,
            num_tokens,
            queries_per_kv,
            frequency_count,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            output.stride(1),
            BLOCK_SIZE=block_size,
            ROPE_STYLE=rope,
            ROTARY_DIM=effective_rotary_dim,
            PASS_DIM=pass_dim,
            BLOCK_N=16,
            BLOCK_F=block_frequency,
            BLOCK_P=triton.next_power_of_2(max(pass_dim, 1)),
        )
    score_paged_keys_mean_precomputed.last_kernel = kernel
    return True


score_paged_keys_mean_precomputed.last_kernel = "uninitialized"


@triton.jit(do_not_specialize=["num_tokens"])
def _copy_kv_slots_kernel(
    k_ptr,
    v_ptr,
    src_slots_ptr,
    dst_slots_ptr,
    num_tokens,
    k_block_stride,
    v_block_stride,
    k_token_stride,
    v_token_stride,
    BLOCK_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    TILE: tl.constexpr,
    TILES: tl.constexpr,
):
    """按槽位把 K 和 V 从源块直接写到互不重叠的目的块。"""
    token_offsets = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = token_offsets < num_tokens
    source = tl.load(src_slots_ptr + token_offsets, mask=token_mask, other=0)
    destination = tl.load(dst_slots_ptr + token_offsets, mask=token_mask, other=0)
    source_block = source // BLOCK_SIZE
    source_within = source - source_block * BLOCK_SIZE
    destination_block = destination // BLOCK_SIZE
    destination_within = destination - destination_block * BLOCK_SIZE
    source_k = source_block * k_block_stride + source_within * k_token_stride
    source_v = source_block * v_block_stride + source_within * v_token_stride
    destination_k = (
        destination_block * k_block_stride + destination_within * k_token_stride
    )
    destination_v = (
        destination_block * v_block_stride + destination_within * v_token_stride
    )
    for tile in tl.static_range(TILES):
        columns = tile * TILE + tl.arange(0, TILE)
        column_mask = columns < WIDTH
        mask = token_mask[:, None] & column_mask[None, :]
        keys = tl.load(k_ptr + source_k[:, None] + columns[None, :], mask=mask, other=0)
        values = tl.load(
            v_ptr + source_v[:, None] + columns[None, :], mask=mask, other=0
        )
        tl.store(k_ptr + destination_k[:, None] + columns[None, :], keys, mask=mask)
        tl.store(v_ptr + destination_v[:, None] + columns[None, :], values, mask=mask)


def _token_columns_packed(cache: torch.Tensor) -> bool:
    """token 内的 head×dim 连续，页间允许 padding。"""
    heads, dim = int(cache.shape[2]), int(cache.shape[3])
    return (
        cache.stride(3) == 1
        and cache.stride(2) == dim
        and cache.stride(1) == heads * dim
    )


def copy_kv_slots_disjoint(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    source_slots: torch.Tensor,
    destination_slots: torch.Tensor,
) -> bool:
    """一次 kernel 搬运互不重叠的 K/V 槽位。布局不满足或非加速器时返回 False。"""
    if not _triton_device(k_cache.device) or not _triton_device(v_cache.device):
        copy_kv_slots_disjoint.last_kernel = "cpu"
        return False
    materialize_kernel = _env_choice(
        "KVCOMPRESS_MATERIALIZE_KERNEL", "auto", {"auto", "disjoint", "workspace"}
    )
    if materialize_kernel == "workspace":
        copy_kv_slots_disjoint.last_kernel = "workspace"
        return False
    if not _triton_available():
        raise RuntimeError("triton is unavailable or failed to import")
    if (
        k_cache.ndim != 4
        or v_cache.shape != k_cache.shape
        or k_cache.dtype != v_cache.dtype
        or source_slots.shape != destination_slots.shape
        or source_slots.ndim != 1
    ):
        raise ValueError("disjoint KV copy requires matching caches and slot vectors")
    same_device = k_cache.device == v_cache.device == source_slots.device
    same_device = same_device and source_slots.device == destination_slots.device
    if not (
        _token_columns_packed(k_cache)
        and _token_columns_packed(v_cache)
        and same_device
    ):
        copy_kv_slots_disjoint.last_kernel = "workspace"
        return False
    width = int(k_cache.shape[2] * k_cache.shape[3])
    if width <= 0 or width > _COPY_MAX_WIDTH:
        copy_kv_slots_disjoint.last_kernel = "workspace"
        return False
    num_tokens = int(source_slots.shape[0])
    tile = 128
    tiles = triton.cdiv(width, tile)
    block_t = 32
    _copy_kv_slots_kernel[(triton.cdiv(max(num_tokens, 1), block_t),)](
        k_cache,
        v_cache,
        source_slots,
        destination_slots,
        num_tokens,
        k_cache.stride(0),
        v_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(1),
        BLOCK_SIZE=int(k_cache.shape[1]),
        WIDTH=width,
        BLOCK_T=block_t,
        TILE=tile,
        TILES=tiles,
    )
    copy_kv_slots_disjoint.last_kernel = "disjoint"
    return True


copy_kv_slots_disjoint.last_kernel = "uninitialized"


@triton.jit(do_not_specialize=["num_tokens"])
def _aggregate_normalized_scores_kernel(
    scores_ptr,
    mean_ptr,
    variance_ptr,
    aggregate_ptr,
    num_tokens,
    score_head_stride,
    num_heads: tl.constexpr,
    MODE: tl.constexpr,
    FIRST_LAYER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token_offsets = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    head_offsets = tl.arange(0, BLOCK_H)
    token_mask = token_offsets < num_tokens
    head_mask = head_offsets < num_heads
    scores = tl.load(
        scores_ptr + head_offsets[None, :] * score_head_stride + token_offsets[:, None],
        mask=token_mask[:, None] & head_mask[None, :],
        other=float("-inf"),
    ).to(tl.float32)
    mean = tl.load(mean_ptr + head_offsets, mask=head_mask, other=0.0).to(tl.float32)
    variance = tl.load(variance_ptr + head_offsets, mask=head_mask, other=0.0).to(
        tl.float32
    )
    # mean/variance 由上层对完整 token 维计算；本 kernel 只做归一化及头间 max。
    # MODE 控制层间累积是 sum 还是 max；mean 的最终除层数在 method 中完成。
    # FIRST_LAYER 也用于 TP 暂存每层独立向量，避免误读 workspace 的旧值。
    normalized = (scores - mean[None, :]) * tl.rsqrt(
        tl.maximum(variance[None, :], 1e-6)
    )
    layer_score = tl.max(normalized, axis=1)
    if FIRST_LAYER:
        result = layer_score
    else:
        previous = tl.load(aggregate_ptr + token_offsets, mask=token_mask, other=0.0)
        if MODE == 0:
            result = previous + layer_score
        else:
            result = tl.maximum(previous, layer_score)
    tl.store(aggregate_ptr + token_offsets, result, mask=token_mask)


def aggregate_normalized_scores(
    scores: torch.Tensor,
    mean: torch.Tensor,
    variance: torch.Tensor,
    aggregate: torch.Tensor,
    num_tokens: int,
    *,
    layer_aggregation: str,
    first_layer: bool,
) -> bool:
    """融合归一化、query 头最大值归约与跨层累加。"""
    if not _triton_device(scores.device):
        return False
    if not _triton_available():
        raise RuntimeError("triton is unavailable or failed to import")
    num_heads = mean.numel()
    block_heads = triton.next_power_of_2(num_heads)
    _aggregate_normalized_scores_kernel[(triton.cdiv(num_tokens, 128),)](
        scores,
        mean,
        variance,
        aggregate,
        num_tokens,
        scores.stride(-2),
        num_heads=num_heads,
        MODE=0 if layer_aggregation == "mean" else 1,
        FIRST_LAYER=first_layer,
        BLOCK_N=128,
        BLOCK_H=block_heads,
    )
    return True
