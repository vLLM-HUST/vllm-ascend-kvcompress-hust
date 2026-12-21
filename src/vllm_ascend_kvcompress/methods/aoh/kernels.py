# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for packed, page-direct GQA on Ascend."""

import triton
import triton.language as tl


@triton.jit
def _page(
    TABLE,
    SLOTS,
    BANKS,
    row,
    head,
    page,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    D: tl.constexpr,
    DTYPE: tl.constexpr,
):
    slot = tl.load(SLOTS + page * HEADS + head)
    block = tl.load(TABLE + row * TABLE_STRIDE + slot // HEADS)
    bank = (slot % HEADS) // WIDTH
    # Banks may have independent storage and padding between kernel pages.
    address = BANKS + bank * 4
    kp = tl.load(address).to(tl.pointer_type(DTYPE))
    vp = tl.load(address + 1).to(tl.pointer_type(DTYPE))
    kstride = tl.load(address + 2)
    vstride = tl.load(address + 3)
    column = slot % WIDTH
    return kp + block.to(tl.int64) * kstride + column * D, vp + block.to(
        tl.int64
    ) * vstride + column * D


@triton.jit
def _start(
    length,
    PREFIX: tl.constexpr,
    FLOOR: tl.constexpr,
    NUM: tl.constexpr,
    DEN: tl.constexpr,
):
    budget = tl.maximum(FLOOR, (length * NUM + DEN - 1) // DEN)
    return PREFIX + tl.maximum(0, length - budget)


@triton.jit
def _task(META, task, DECODE: tl.constexpr):
    if DECODE:
        end = tl.load(META + task)
        return task, task, tl.where(end > 0, 1, 0), tl.maximum(0, end - 1), task * 0
    meta = META + task * 5
    row = tl.load(meta)
    base = tl.load(meta + 1)
    count = tl.load(meta + 2)
    begin = tl.load(meta + 3)
    offset = tl.load(meta + 4)
    return row, base, count, begin, offset


@triton.jit(do_not_specialize=["layer"])
def _append(
    K,
    V,
    META,
    TABLE,
    SLOTS,
    BANKS,
    LABELS,
    layer,
    SK: tl.constexpr,
    SV: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    D: tl.constexpr,
    PREFIX: tl.constexpr,
    FLOOR: tl.constexpr,
    NUM: tl.constexpr,
    DEN: tl.constexpr,
    TILE: tl.constexpr,
):
    # One program writes a short run. It may straddle a cache page.
    task = tl.program_id(0)
    col = tl.program_id(1)
    row, base, count, begin, offset = _task(META, task, False)
    head = layer * WIDTH + col
    d = tl.arange(0, D)
    # Resolve each page just once per tile. Skip discarded tiles before
    # following the indirect page pointers or reading the input K/V.
    full = tl.load(LABELS + head)
    start = _start(begin + count, PREFIX, FLOOR, NUM, DEN)
    first = begin + offset
    end = begin + tl.minimum(count, offset + TILE)
    if (full != 0) | (first < PREFIX) | (end > start):
        for page in range(first // 128, tl.cdiv(end, 128)):
            kp, vp = _page(
                TABLE,
                SLOTS,
                BANKS,
                row,
                head,
                page,
                WIDTH,
                HEADS,
                TABLE_STRIDE,
                D,
                K.dtype.element_ty,
            )
            pos = tl.maximum(first, page * 128) + tl.arange(0, TILE)
            live = (pos < tl.minimum(end, (page + 1) * 128)) & (
                (full != 0) | (pos < PREFIX) | (pos >= start)
            )
            src = (base + pos - begin).to(tl.int64)
            dst = ((pos - page * 128) * WIDTH * D)[:, None] + d[None, :]
            k = tl.load(
                K + src[:, None] * SK + col * D + d[None, :],
                mask=live[:, None],
                other=0.0,
            )
            v = tl.load(
                V + src[:, None] * SV + col * D + d[None, :],
                mask=live[:, None],
                other=0.0,
            )
            tl.store(kp + dst, k, mask=live[:, None])
            tl.store(vp + dst, v, mask=live[:, None])


@triton.jit(do_not_specialize=["layer"])
def _attention(
    Q,
    K,
    V,
    OUT,
    META,
    TABLE,
    SLOTS,
    BANKS,
    LABELS,
    PARTS,
    layer,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SO: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
    PREFIX: tl.constexpr,
    FLOOR: tl.constexpr,
    NUM: tl.constexpr,
    DEN: tl.constexpr,
    DECODE: tl.constexpr,
    SPLITS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    # Decode groups Q heads. Prefill tiles Q positions for strided DMA.
    # Keep splits of a request adjacent on the fastest grid dimension.
    task = tl.program_id(0) // SPLITS
    h = tl.program_id(1)
    col = h if DECODE else h // G
    split = tl.program_id(0) % SPLITS
    row, base, count, begin, offset = _task(META, task, DECODE)
    head = layer * WIDTH + col
    full = tl.load(LABELS + head)
    m = tl.arange(0, M)
    d = tl.arange(0, D)
    if DECODE:
        t = m * 0
        valid_q = m < G
        qi = base.to(tl.int64) * SQ + (col * G + m) * D
        oi = base.to(tl.int64) * SO + (col * G + m) * D
    else:
        t = offset + m
        valid_q = t < count
        qi = (base + t).to(tl.int64) * SQ + h * D
        oi = (base + t).to(tl.int64) * SO + h * D
    length = begin + t + 1
    starts = _start(length, PREFIX, FLOOR, NUM, DEN)
    first = begin + offset + 1
    last = begin + tl.minimum(count, offset + M)
    # Align the start of the uncommitted input chunk to the next KV tile.
    # Decode seeds the first split with the new token and scans only history.
    history = begin
    if DECODE:
        last = begin
    pad = tl.cdiv(history, N) * N - history
    limit = last
    if not DECODE:
        limit += pad
    tail = tl.minimum(first, _start(first, PREFIX, FLOOR, NUM, DEN))
    prefix = tl.minimum(last, PREFIX)
    if not DECODE:
        tail += tl.where(tail >= history, pad, 0)
        prefix += tl.where(prefix > history, pad, 0)
    keep = tl.cdiv(prefix, N)
    gap = tl.where(full != 0, 0, tl.maximum(0, tail // N - keep))
    tiles = tl.where(count > 0, tl.cdiv(limit, N) - gap, 0)
    lo = tiles * split // SPLITS
    hi = tiles * (split + 1) // SPLITS
    if SPLITS > 1:
        # A fixed graph grid may be much larger than the visible history.
        # Skip Q loads on idle splits. Always initialize their result vectors
        # to zero so the merge can use an unconditional strided load.
        active = (hi > lo) | ((split == 0) & (count > 0))
        valid_q = valid_q & active
    q = tl.load(Q + qi[:, None] + d[None, :], mask=valid_q[:, None], other=0.0)
    maximum = tl.full((M,), -1.0e30, tl.float32)
    denom = tl.full((M,), 0.0, tl.float32)
    acc = tl.full((M, D), 0.0, tl.float32)
    if DECODE:  # noqa: SIM102 - compile out the whole branch for prefill.
        # Only one writer per (request, KV head). No split reads the slot
        # being written, even when it recycles an expired local page.
        if (split == 0) & (count > 0):
            new_kp, new_vp = _page(
                TABLE,
                SLOTS,
                BANKS,
                row,
                head,
                begin // 128,
                WIDTH,
                HEADS,
                TABLE_STRIDE,
                D,
                K.dtype.element_ty,
            )
            src = base.to(tl.int64)
            dst = (begin % 128) * WIDTH * D + d
            new_k = tl.load(K + src * SK + col * D + d)
            new_v = tl.load(V + src * SV + col * D + d)
            tl.store(new_kp + dst, new_k)
            tl.store(new_vp + dst, new_v)
            maximum = (
                tl.sum(q.to(tl.float32) * new_k[None, :].to(tl.float32), 1) * SCALE
            )
            denom = tl.full((M,), 1.0, tl.float32)
            acc = tl.broadcast_to(new_v[None, :].to(tl.float32), (M, D))
    for b in range(lo, hi):
        origin = (b + tl.where(b >= keep, gap, 0)) * N
        j = tl.arange(0, N)
        if True if DECODE else origin < history:
            kp, vp = _page(
                TABLE,
                SLOTS,
                BANKS,
                row,
                head,
                origin // 128,
                WIDTH,
                HEADS,
                TABLE_STRIDE,
                D,
                Q.dtype.element_ty,
            )
            pos = origin + j
            address = ((origin % 128 + j) * WIDTH * D)[:, None] + d[None, :]
            # Mask evicted positions even on boundary pages. Stale values
            # may include NaNs, for which multiplication by zero is unsafe.
            live = (pos < history) & (
                (full != 0)
                | (pos < PREFIX)
                | (pos >= _start(first, PREFIX, FLOOR, NUM, DEN))
            )
            keys = tl.load(kp + address, mask=live[:, None], other=0.0)
            values = tl.load(vp + address, mask=live[:, None], other=0.0)
        else:
            pos = origin - pad + j
            live = pos < last
            src = (base + pos - begin).to(tl.int64)
            keys = tl.load(
                K + src[:, None] * SK + col * D + d[None, :],
                mask=live[:, None],
                other=0.0,
            )
            values = tl.load(
                V + src[:, None] * SV + col * D + d[None, :],
                mask=live[:, None],
                other=0.0,
            )
        if DECODE:
            mask = live[None, :]
        else:
            causal = pos[None, :] < length[:, None]
            visible = (
                (full != 0)
                | (pos[None, :] < PREFIX)
                | (pos[None, :] >= starts[:, None])
            )
            mask = live[None, :] & causal & visible & valid_q[:, None]
        scores = tl.dot(q, tl.trans(keys)) * SCALE
        scores = tl.where(mask, scores, -1.0e30)
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        alpha = tl.exp(maximum - new_max)
        prob = tl.where(mask, tl.exp(scores - new_max[:, None]), 0.0)
        denom = denom * alpha + tl.sum(prob, 1)
        acc = acc * alpha[:, None] + tl.dot(prob.to(values.dtype), values)
        maximum = new_max
    if SPLITS == 1:
        result = acc / tl.maximum(denom[:, None], 1.0e-20)
        if DECODE:
            valid_q = m < G
        tl.store(OUT + oi[:, None] + d[None, :], result, mask=valid_q[:, None])
    else:
        # Only decode splits the KV dimension. Empty splits contribute zero.
        # One aligned header followed by a dense G x D matrix. Interleaving
        # statistics with each vector forces strided stores on Ascend.
        part = ((task * WIDTH + col) * SPLITS + split) * G
        out = PARTS + part * (D + 8)
        tl.store(out + m, maximum)
        tl.store(out + G + m, denom)
        tl.store(out + G * 8 + m[:, None] * D + d[None, :], acc)


@triton.jit
def _merge(
    PARTS,
    OUT,
    SO: tl.constexpr,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    addr = PARTS + ((row * WIDTH + h // G) * G * SPLITS + s * G) * (D + 8)
    mx = tl.load(addr + h % G)
    mass = tl.load(addr + G + h % G)
    alpha = tl.exp(mx - tl.max(mx, 0))
    norm = tl.maximum(tl.sum(alpha * mass, 0), 1.0e-20)
    acc = tl.load(addr[:, None] + G * 8 + h % G * D + d[None, :])
    out = tl.sum(acc * alpha[:, None], 0) / norm
    tl.store(OUT + row * SO + h * D + d, out)


@triton.jit(do_not_specialize=["layer", "col"])
def _pack(
    K,
    V,
    PK,
    PV,
    PLAN,
    TABLE,
    SLOTS,
    BANKS,
    layer,
    col,
    SK: tl.constexpr,
    SV: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
):
    # Each program resolves at most one cache page. Negative rows read the
    # in-flight chunk, including V views of fused QKV projections.
    job = PLAN + tl.program_id(0) * 4
    row = tl.load(job)
    src = tl.load(job + 1)
    dst = tl.load(job + 2)
    size = tl.load(job + 3)
    i = tl.arange(0, TILE)
    d = tl.arange(0, D)
    valid = i[:, None] < size
    if row >= 0:
        kp, vp = _page(
            TABLE,
            SLOTS,
            BANKS,
            row,
            layer * WIDTH + col,
            src // 128,
            WIDTH,
            HEADS,
            TABLE_STRIDE,
            D,
            K.dtype.element_ty,
        )
        addr = ((src % 128 + i) * WIDTH * D)[:, None] + d[None, :]
        k = tl.load(kp + addr, mask=valid, other=0.0)
        v = tl.load(vp + addr, mask=valid, other=0.0)
    else:
        pos = (src + i).to(tl.int64)
        k = tl.load(K + pos[:, None] * SK + col * D + d[None, :], mask=valid, other=0.0)
        v = tl.load(V + pos[:, None] * SV + col * D + d[None, :], mask=valid, other=0.0)
    addr = (dst + i)[:, None] * D + d[None, :]
    tl.store(PK + addr, k, mask=valid)
    tl.store(PV + addr, v, mask=valid)
