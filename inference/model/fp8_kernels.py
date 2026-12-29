"""Fused Hopper SM90 Triton kernels for MAGI-2 FP8 inference."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_FP8_MAX = 448.0


@triton.jit
def _rmsnorm_quant_fp8_kernel(
    x_ptr,
    w_ptr,
    q_ptr,
    s_ptr,
    bf_ptr,
    S0,
    S1,
    C: tl.constexpr,
    EPS: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    HAS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_base = x_ptr + row * C
    ss = 0.0
    for start in tl.static_range(0, C, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < C
        xv = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(xv * xv, axis=0)
    inv = tl.rsqrt(ss / C + EPS)
    if NUM_MODALITY > 1:
        mod = tl.where(row < S0, 0, tl.where(row < S0 + S1, 1, 2))
    else:
        mod = 0
    w_base = w_ptr + mod * C
    amax = 0.0
    for start in tl.static_range(0, C, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < C
        xv = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (xv * inv * wv).to(tl.bfloat16)
        if HAS_BF16:
            tl.store(bf_ptr + row * C + offs, y, mask=mask)
        amax = tl.maximum(amax, tl.max(tl.abs(y.to(tl.float32)), axis=0))
    amax = tl.maximum(amax, 1e-12)
    scale = amax / 448.0
    for start in tl.static_range(0, C, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < C
        if HAS_BF16:
            yf = tl.load(bf_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            xv = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_base + offs, mask=mask, other=0.0).to(tl.float32)
            yf = (xv * inv * wv).to(tl.bfloat16).to(tl.float32)
        q = tl.minimum(tl.maximum(yf / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row * C + offs, q, mask=mask)
    tl.store(s_ptr + row, scale)


def rmsnorm_quant_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    sizes: list[int],
    num_modality: int,
    eps: float = 1e-6,
    out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    rows, cols = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows, dtype=torch.float32, device=x.device)
    bf = torch.empty_like(x, dtype=torch.bfloat16) if out_bf16 else None
    s0 = sizes[0] if len(sizes) > 0 else 0
    s1 = sizes[1] if len(sizes) > 1 else 0
    _rmsnorm_quant_fp8_kernel[(rows,)](
        x,
        weight,
        q,
        scales,
        bf if out_bf16 else q,
        s0,
        s1,
        C=cols,
        EPS=eps,
        NUM_MODALITY=num_modality,
        HAS_BF16=out_bf16,
        BLOCK=1024,
        num_warps=4,
    )
    return q, scales, bf


@triton.jit
def _rmsnorm_bf16_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    S0,
    S1,
    C: tl.constexpr,
    EPS: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_base = x_ptr + row * C
    ss = 0.0
    for start in tl.static_range(0, C, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < C
        xv = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(xv * xv, axis=0)
    inv = tl.rsqrt(ss / C + EPS)
    if NUM_MODALITY > 1:
        mod = tl.where(row < S0, 0, tl.where(row < S0 + S1, 1, 2))
    else:
        mod = 0
    w_base = w_ptr + mod * C
    out_base = out_ptr + row * C
    for start in tl.static_range(0, C, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < C
        xv = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (xv * inv) * wv
        tl.store(out_base + offs, y.to(tl.bfloat16), mask=mask)


def rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    sizes: list[int],
    num_modality: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty_like(x, dtype=torch.bfloat16)
    if rows == 0:
        return out
    s0 = sizes[0] if len(sizes) > 0 else 0
    s1 = sizes[1] if len(sizes) > 1 else 0
    _rmsnorm_bf16_kernel[(rows,)](
        x,
        weight,
        out,
        s0,
        s1,
        C=cols,
        EPS=eps,
        NUM_MODALITY=num_modality,
        BLOCK=1024,
        num_warps=4,
    )
    return out


@triton.jit
def _rms_inv_kernel(
    x_ptr,
    out_ptr,
    K: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = x_ptr + row * K
    ss = 0.0
    for start in tl.static_range(0, K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < K
        xv = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(xv * xv, axis=0)
    tl.store(out_ptr + row, tl.rsqrt(ss / K + EPS))


def rms_inv(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty(rows, dtype=torch.float32, device=x.device)
    _rms_inv_kernel[(rows,)](x, out, K=cols, EPS=eps, BLOCK=2048, num_warps=4)
    return out


@triton.jit
def _sinkhorn_mhc_kernel(
    h_ptr,
    inv_ptr,
    b_ptr,
    post_ptr,
    res_ptr,
    pre_ptr,
    SHAPE: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    inv = tl.load(inv_ptr + row)
    hrow = h_ptr + row * (8 + SHAPE * SHAPE)
    pbase = b_ptr
    pre0 = tl.load(hrow + 0).to(tl.float32) * inv + tl.load(pbase + 0)
    pre1 = tl.load(hrow + 1).to(tl.float32) * inv + tl.load(pbase + 1)
    pre2 = tl.load(hrow + 2).to(tl.float32) * inv + tl.load(pbase + 2)
    pre3 = tl.load(hrow + 3).to(tl.float32) * inv + tl.load(pbase + 3)
    post0 = tl.load(hrow + 4).to(tl.float32) * inv + tl.load(pbase + 4)
    post1 = tl.load(hrow + 5).to(tl.float32) * inv + tl.load(pbase + 5)
    post2 = tl.load(hrow + 6).to(tl.float32) * inv + tl.load(pbase + 6)
    post3 = tl.load(hrow + 7).to(tl.float32) * inv + tl.load(pbase + 7)
    r00 = tl.load(hrow + 8).to(tl.float32) * inv + tl.load(pbase + 8)
    r01 = tl.load(hrow + 9).to(tl.float32) * inv + tl.load(pbase + 9)
    r02 = tl.load(hrow + 10).to(tl.float32) * inv + tl.load(pbase + 10)
    r03 = tl.load(hrow + 11).to(tl.float32) * inv + tl.load(pbase + 11)
    r10 = tl.load(hrow + 12).to(tl.float32) * inv + tl.load(pbase + 12)
    r11 = tl.load(hrow + 13).to(tl.float32) * inv + tl.load(pbase + 13)
    r12 = tl.load(hrow + 14).to(tl.float32) * inv + tl.load(pbase + 14)
    r13 = tl.load(hrow + 15).to(tl.float32) * inv + tl.load(pbase + 15)
    r20 = tl.load(hrow + 16).to(tl.float32) * inv + tl.load(pbase + 16)
    r21 = tl.load(hrow + 17).to(tl.float32) * inv + tl.load(pbase + 17)
    r22 = tl.load(hrow + 18).to(tl.float32) * inv + tl.load(pbase + 18)
    r23 = tl.load(hrow + 19).to(tl.float32) * inv + tl.load(pbase + 19)
    r30 = tl.load(hrow + 20).to(tl.float32) * inv + tl.load(pbase + 20)
    r31 = tl.load(hrow + 21).to(tl.float32) * inv + tl.load(pbase + 21)
    r32 = tl.load(hrow + 22).to(tl.float32) * inv + tl.load(pbase + 22)
    r33 = tl.load(hrow + 23).to(tl.float32) * inv + tl.load(pbase + 23)
    mx0 = tl.maximum(tl.maximum(r00, r01), tl.maximum(r02, r03))
    e00 = tl.exp(r00 - mx0)
    e01 = tl.exp(r01 - mx0)
    e02 = tl.exp(r02 - mx0)
    e03 = tl.exp(r03 - mx0)
    s0 = e00 + e01 + e02 + e03
    m00 = e00 / s0 + EPS
    m01 = e01 / s0 + EPS
    m02 = e02 / s0 + EPS
    m03 = e03 / s0 + EPS
    mx1 = tl.maximum(tl.maximum(r10, r11), tl.maximum(r12, r13))
    e10 = tl.exp(r10 - mx1)
    e11 = tl.exp(r11 - mx1)
    e12 = tl.exp(r12 - mx1)
    e13 = tl.exp(r13 - mx1)
    s1 = e10 + e11 + e12 + e13
    m10 = e10 / s1 + EPS
    m11 = e11 / s1 + EPS
    m12 = e12 / s1 + EPS
    m13 = e13 / s1 + EPS
    mx2 = tl.maximum(tl.maximum(r20, r21), tl.maximum(r22, r23))
    e20 = tl.exp(r20 - mx2)
    e21 = tl.exp(r21 - mx2)
    e22 = tl.exp(r22 - mx2)
    e23 = tl.exp(r23 - mx2)
    s2 = e20 + e21 + e22 + e23
    m20 = e20 / s2 + EPS
    m21 = e21 / s2 + EPS
    m22 = e22 / s2 + EPS
    m23 = e23 / s2 + EPS
    mx3 = tl.maximum(tl.maximum(r30, r31), tl.maximum(r32, r33))
    e30 = tl.exp(r30 - mx3)
    e31 = tl.exp(r31 - mx3)
    e32 = tl.exp(r32 - mx3)
    e33 = tl.exp(r33 - mx3)
    s3 = e30 + e31 + e32 + e33
    m30 = e30 / s3 + EPS
    m31 = e31 / s3 + EPS
    m32 = e32 / s3 + EPS
    m33 = e33 / s3 + EPS
    for _ in tl.range(0, ITERS):
        c0 = m00 + m10 + m20 + m30 + EPS
        c1 = m01 + m11 + m21 + m31 + EPS
        c2 = m02 + m12 + m22 + m32 + EPS
        c3 = m03 + m13 + m23 + m33 + EPS
        m00 = m00 / c0
        m01 = m01 / c1
        m02 = m02 / c2
        m03 = m03 / c3
        m10 = m10 / c0
        m11 = m11 / c1
        m12 = m12 / c2
        m13 = m13 / c3
        m20 = m20 / c0
        m21 = m21 / c1
        m22 = m22 / c2
        m23 = m23 / c3
        m30 = m30 / c0
        m31 = m31 / c1
        m32 = m32 / c2
        m33 = m33 / c3
        w0 = m00 + m01 + m02 + m03 + EPS
        w1 = m10 + m11 + m12 + m13 + EPS
        w2 = m20 + m21 + m22 + m23 + EPS
        w3 = m30 + m31 + m32 + m33 + EPS
        m00 = m00 / w0
        m01 = m01 / w0
        m02 = m02 / w0
        m03 = m03 / w0
        m10 = m10 / w1
        m11 = m11 / w1
        m12 = m12 / w1
        m13 = m13 / w1
        m20 = m20 / w2
        m21 = m21 / w2
        m22 = m22 / w2
        m23 = m23 / w2
        m30 = m30 / w3
        m31 = m31 / w3
        m32 = m32 / w3
        m33 = m33 / w3
    out_p = post_ptr + row * 4
    out_r = res_ptr + row * 16
    out_pre = pre_ptr + row * 4
    tl.store(out_pre + 0, (1.0 / (1.0 + tl.exp(-pre0))).to(tl.bfloat16))
    tl.store(out_pre + 1, (1.0 / (1.0 + tl.exp(-pre1))).to(tl.bfloat16))
    tl.store(out_pre + 2, (1.0 / (1.0 + tl.exp(-pre2))).to(tl.bfloat16))
    tl.store(out_pre + 3, (1.0 / (1.0 + tl.exp(-pre3))).to(tl.bfloat16))
    tl.store(out_p + 0, (2.0 / (1.0 + tl.exp(-post0))).to(tl.bfloat16))
    tl.store(out_p + 1, (2.0 / (1.0 + tl.exp(-post1))).to(tl.bfloat16))
    tl.store(out_p + 2, (2.0 / (1.0 + tl.exp(-post2))).to(tl.bfloat16))
    tl.store(out_p + 3, (2.0 / (1.0 + tl.exp(-post3))).to(tl.bfloat16))
    tl.store(out_r + 0, m00.to(tl.bfloat16))
    tl.store(out_r + 1, m01.to(tl.bfloat16))
    tl.store(out_r + 2, m02.to(tl.bfloat16))
    tl.store(out_r + 3, m03.to(tl.bfloat16))
    tl.store(out_r + 4, m10.to(tl.bfloat16))
    tl.store(out_r + 5, m11.to(tl.bfloat16))
    tl.store(out_r + 6, m12.to(tl.bfloat16))
    tl.store(out_r + 7, m13.to(tl.bfloat16))
    tl.store(out_r + 8, m20.to(tl.bfloat16))
    tl.store(out_r + 9, m21.to(tl.bfloat16))
    tl.store(out_r + 10, m22.to(tl.bfloat16))
    tl.store(out_r + 11, m23.to(tl.bfloat16))
    tl.store(out_r + 12, m30.to(tl.bfloat16))
    tl.store(out_r + 13, m31.to(tl.bfloat16))
    tl.store(out_r + 14, m32.to(tl.bfloat16))
    tl.store(out_r + 15, m33.to(tl.bfloat16))


def sinkhorn_mhc(
    h_raw: torch.Tensor,
    inv_rms: torch.Tensor,
    bias: torch.Tensor,
    shape: int = 4,
    iters: int = 20,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = h_raw.shape[0]
    post = torch.empty(rows, shape, dtype=torch.bfloat16, device=h_raw.device)
    res = torch.empty(rows, shape, shape, dtype=torch.bfloat16, device=h_raw.device)
    pre = torch.empty(rows, shape, dtype=torch.bfloat16, device=h_raw.device)
    _sinkhorn_mhc_kernel[(rows,)](
        h_raw,
        inv_rms,
        bias,
        post,
        res,
        pre,
        SHAPE=shape,
        ITERS=iters,
        EPS=eps,
        num_warps=1,
    )
    return post, res, pre


@triton.jit
def _mhc_mixed_kernel(
    s_ptr,
    pre_ptr,
    out_ptr,
    C: tl.constexpr,
    N: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // N_BLOCKS
    blk = pid % N_BLOCKS
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < C
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    sbase = s_ptr + row * (N * C)
    for i in tl.static_range(N):
        w = tl.load(pre_ptr + row * N + i).to(tl.float32)
        sv = tl.load(sbase + i * C + offs, mask=mask, other=0.0).to(tl.float32)
        acc += w * sv
    tl.store(out_ptr + row * C + offs, acc.to(tl.bfloat16), mask=mask)


def mhc_mixed(s: torch.Tensor, pre_w: torch.Tensor) -> torch.Tensor:
    rows, n, cols = s.shape
    out = torch.empty(rows, cols, dtype=torch.bfloat16, device=s.device)
    block = 512
    n_blocks = triton.cdiv(cols, block)
    _mhc_mixed_kernel[(rows * n_blocks,)](
        s,
        pre_w,
        out,
        C=cols,
        N=n,
        N_BLOCKS=n_blocks,
        BLOCK=block,
        num_warps=4,
    )
    return out


@triton.jit
def _mhc_post_kernel(
    s_ptr,
    branch_ptr,
    hpost_ptr,
    hres_ptr,
    out_ptr,
    C: tl.constexpr,
    N: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // N_BLOCKS
    blk = pid % N_BLOCKS
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < C
    sbase = s_ptr + row * (N * C)
    obase = out_ptr + row * (N * C)
    s0 = tl.load(sbase + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sbase + C + offs, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sbase + 2 * C + offs, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(sbase + 3 * C + offs, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)
    p0 = tl.load(hpost_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(hpost_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(hpost_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(hpost_ptr + row * 4 + 3).to(tl.float32)
    rbase = hres_ptr + row * 16
    r00 = tl.load(rbase + 0).to(tl.float32)
    r01 = tl.load(rbase + 1).to(tl.float32)
    r02 = tl.load(rbase + 2).to(tl.float32)
    r03 = tl.load(rbase + 3).to(tl.float32)
    r10 = tl.load(rbase + 4).to(tl.float32)
    r11 = tl.load(rbase + 5).to(tl.float32)
    r12 = tl.load(rbase + 6).to(tl.float32)
    r13 = tl.load(rbase + 7).to(tl.float32)
    r20 = tl.load(rbase + 8).to(tl.float32)
    r21 = tl.load(rbase + 9).to(tl.float32)
    r22 = tl.load(rbase + 10).to(tl.float32)
    r23 = tl.load(rbase + 11).to(tl.float32)
    r30 = tl.load(rbase + 12).to(tl.float32)
    r31 = tl.load(rbase + 13).to(tl.float32)
    r32 = tl.load(rbase + 14).to(tl.float32)
    r33 = tl.load(rbase + 15).to(tl.float32)
    y0 = ((r00 * s0 + r01 * s1) + (r02 * s2 + r03 * s3)) + p0 * branch
    y1 = ((r10 * s0 + r11 * s1) + (r12 * s2 + r13 * s3)) + p1 * branch
    y2 = ((r20 * s0 + r21 * s1) + (r22 * s2 + r23 * s3)) + p2 * branch
    y3 = ((r30 * s0 + r31 * s1) + (r32 * s2 + r33 * s3)) + p3 * branch
    tl.store(obase + offs, y0.to(tl.bfloat16), mask=mask)
    tl.store(obase + C + offs, y1.to(tl.bfloat16), mask=mask)
    tl.store(obase + 2 * C + offs, y2.to(tl.bfloat16), mask=mask)
    tl.store(obase + 3 * C + offs, y3.to(tl.bfloat16), mask=mask)


def mhc_post(s: torch.Tensor, branch: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    rows, n, cols = s.shape
    out = torch.empty_like(s)
    block = 512
    n_blocks = triton.cdiv(cols, block)
    _mhc_post_kernel[(rows * n_blocks,)](
        s,
        branch,
        h_post,
        h_res,
        out,
        C=cols,
        N=n,
        N_BLOCKS=n_blocks,
        BLOCK=block,
        num_warps=4,
    )
    return out


@triton.jit
def _qkv_norm_rope_pack_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    rope_ptr,
    inv_ptr,
    q_send_ptr,
    kv_send_ptr,
    S0,
    S1,
    T_LOCAL,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NUM_Q: tl.constexpr,
    NUM_KV: tl.constexpr,
    N_HEADS: tl.constexpr,
    Q_LOCAL: tl.constexpr,
    KV_LOCAL: tl.constexpr,
    NUM_MODALITY: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    seq = pid // N_HEADS
    head = pid % N_HEADS
    src = tl.load(inv_ptr + seq).to(tl.int64)
    if NUM_MODALITY > 1:
        mod = tl.where(src < S0, 0, tl.where(src < S0 + S1, 1, 2))
    else:
        mod = 0
    QKV_DIM: tl.constexpr = Q_SIZE + 2 * KV_SIZE
    KV_DIM: tl.constexpr = 2 * KV_LOCAL
    d = tl.arange(0, BLOCK_D)
    dmask = d < D
    HALF: tl.constexpr = ROPE_DIM // 2
    ROT: tl.constexpr = 2 * HALF
    first = dmask & (d < HALF)
    second = dmask & (d >= HALF) & (d < ROT)
    rotated = first | second
    j = tl.where(first, d, tl.where(second, d - HALF, 0))
    partner_off = tl.where(first, d + HALF, tl.where(second, d - HALF, 0))
    if head < NUM_Q:
        in_base = qkv_ptr + src * QKV_DIM + head * D
        w_base = qw_ptr + mod * D
        x = tl.load(in_base + d, mask=dmask, other=0.0).to(tl.float32)
        w = tl.load(w_base + d, mask=dmask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        y = x * inv_rms * w
        rope_base = rope_ptr + seq * ROPE_DIM
        sin = tl.load(rope_base + j, mask=rotated, other=0.0).to(tl.float32)
        cos = tl.load(rope_base + HALF + j, mask=rotated, other=0.0).to(tl.float32)
        partner = tl.load(in_base + partner_off, mask=rotated, other=0.0).to(tl.float32) * inv_rms
        partner = partner * tl.load(w_base + partner_off, mask=rotated, other=0.0).to(tl.float32)
        rotated_out = tl.where(first, y * cos - partner * sin, y * cos + partner * sin)
        out = tl.where(rotated, rotated_out, y)
        rank = head // Q_LOCAL
        local = head % Q_LOCAL
        out_base = q_send_ptr + rank * (T_LOCAL * Q_LOCAL * D) + seq * (Q_LOCAL * D) + local * D
        tl.store(out_base + d, out.to(tl.bfloat16), mask=dmask)
    elif head < NUM_Q + NUM_KV:
        kh = head - NUM_Q
        in_base = qkv_ptr + src * QKV_DIM + Q_SIZE + kh * D
        w_base = kw_ptr + mod * D
        x = tl.load(in_base + d, mask=dmask, other=0.0).to(tl.float32)
        w = tl.load(w_base + d, mask=dmask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        y = x * inv_rms * w
        rope_base = rope_ptr + seq * ROPE_DIM
        sin = tl.load(rope_base + j, mask=rotated, other=0.0).to(tl.float32)
        cos = tl.load(rope_base + HALF + j, mask=rotated, other=0.0).to(tl.float32)
        partner = tl.load(in_base + partner_off, mask=rotated, other=0.0).to(tl.float32) * inv_rms
        partner = partner * tl.load(w_base + partner_off, mask=rotated, other=0.0).to(tl.float32)
        rotated_out = tl.where(first, y * cos - partner * sin, y * cos + partner * sin)
        out = tl.where(rotated, rotated_out, y)
        rank = kh // KV_LOCAL
        local = kh % KV_LOCAL
        out_base = kv_send_ptr + rank * (T_LOCAL * KV_DIM * D) + seq * (KV_DIM * D) + local * D
        tl.store(out_base + d, out.to(tl.bfloat16), mask=dmask)
    else:
        vh = head - NUM_Q - NUM_KV
        in_base = qkv_ptr + src * QKV_DIM + Q_SIZE + KV_SIZE + vh * D
        v = tl.load(in_base + d, mask=dmask, other=0.0)
        rank = vh // KV_LOCAL
        local = vh % KV_LOCAL
        out_base = kv_send_ptr + rank * (T_LOCAL * KV_DIM * D) + seq * (KV_DIM * D) + (KV_LOCAL + local) * D
        tl.store(out_base + d, v, mask=dmask)


def qkv_norm_rope_pack(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope: torch.Tensor,
    inv_perm: torch.Tensor,
    sizes: list[int],
    num_q: int,
    num_kv: int,
    head_dim: int,
    ws: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = qkv.shape[0]
    q_size = num_q * head_dim
    kv_size = num_kv * head_dim
    q_local = num_q // ws
    kv_local = num_kv // ws
    rope_dim = rope.shape[-1]
    if rope_dim > head_dim or rope_dim % 2:
        raise ValueError(f"RoPE width {rope_dim} must be even and no larger than head_dim {head_dim}")
    q_send = torch.empty(ws, rows, q_local, head_dim, dtype=torch.bfloat16, device=qkv.device)
    kv_send = torch.empty(ws, rows, 2 * kv_local, head_dim, dtype=torch.bfloat16, device=qkv.device)
    s0 = sizes[0] if len(sizes) > 0 else 0
    s1 = sizes[1] if len(sizes) > 1 else 0
    num_modality = q_weight.numel() // head_dim
    num_heads = num_q + 2 * num_kv
    _qkv_norm_rope_pack_kernel[(rows * num_heads,)](
        qkv,
        q_weight,
        k_weight,
        rope,
        inv_perm,
        q_send,
        kv_send,
        s0,
        s1,
        rows,
        Q_SIZE=q_size,
        KV_SIZE=kv_size,
        D=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        ROPE_DIM=rope_dim,
        NUM_Q=num_q,
        NUM_KV=num_kv,
        N_HEADS=num_heads,
        Q_LOCAL=q_local,
        KV_LOCAL=kv_local,
        NUM_MODALITY=num_modality,
        EPS=1e-6,
        num_warps=1,
    )
    return q_send, kv_send


@triton.jit
def _lse_sink_pack_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    send_ptr,
    T_LOCAL,
    VALID,
    LSE_STRIDE,
    OUT_ROW_STRIDE,
    OUT_HEAD_STRIDE,
    H_LOCAL: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    head = pid % H_LOCAL
    tmp = pid // H_LOCAL
    row = tmp % T_LOCAL
    dest = tmp // T_LOCAL
    g = dest * T_LOCAL + row
    offs = tl.arange(0, D)
    if g < VALID:
        lse = tl.load(lse_ptr + head * LSE_STRIDE + g)
        sink = tl.load(sinks_ptr + head)
        w = 1.0 / (1.0 + tl.exp(-(lse - sink)))
        x = tl.load(out_ptr + g * OUT_ROW_STRIDE + head * OUT_HEAD_STRIDE + offs).to(tl.float32)
        y = (x * w).to(tl.bfloat16)
    else:
        y = tl.zeros((D,), dtype=tl.bfloat16)
    tl.store(send_ptr + ((dest * T_LOCAL + row) * H_LOCAL + head) * D + offs, y)


def lse_sink_pack(
    out: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    ws: int,
    s_global: Optional[int] = None,
) -> torch.Tensor:
    if s_global is None:
        s_global = out.shape[0]
    h_local, head_dim = out.shape[1], out.shape[2]
    t_local = s_global // ws
    send = torch.empty(ws, t_local, h_local, head_dim, dtype=out.dtype, device=out.device)
    _lse_sink_pack_kernel[(ws * t_local * h_local,)](
        out,
        lse,
        sinks,
        send,
        t_local,
        valid,
        lse.shape[-1],
        out.stride(0),
        out.stride(1),
        H_LOCAL=h_local,
        D=head_dim,
        num_warps=4,
    )
    return send


@triton.jit
def _gate_perm_quant_kernel(
    recv_ptr,
    g_ptr,
    perm_ptr,
    q_ptr,
    s_ptr,
    T_LOCAL,
    H_LOCAL: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    orig = tl.load(perm_ptr + row).to(tl.int64)
    total: tl.constexpr = NUM_HEADS * D
    amax = 0.0
    for start in tl.static_range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        head = offs // D
        d = offs % D
        rank = (head // H_LOCAL).to(tl.int64)
        local = (head % H_LOCAL).to(tl.int64)
        roff = rank * (T_LOCAL * H_LOCAL * D) + orig * (H_LOCAL * D) + local * D + d
        x = tl.load(recv_ptr + roff).to(tl.float32)
        gv = tl.load(g_ptr + row * NUM_HEADS + head).to(tl.float32)
        gate = 1.0 / (1.0 + tl.exp(-gv))
        y = (x * gate).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))
    amax = tl.maximum(amax, 1e-12)
    scale = amax / 448.0
    for start in tl.static_range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        head = offs // D
        d = offs % D
        rank = (head // H_LOCAL).to(tl.int64)
        local = (head % H_LOCAL).to(tl.int64)
        roff = rank * (T_LOCAL * H_LOCAL * D) + orig * (H_LOCAL * D) + local * D + d
        x = tl.load(recv_ptr + roff).to(tl.float32)
        gv = tl.load(g_ptr + row * NUM_HEADS + head).to(tl.float32)
        gate = 1.0 / (1.0 + tl.exp(-gv))
        y = (x * gate).to(tl.bfloat16).to(tl.float32)
        q = tl.minimum(tl.maximum(y / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row * total + offs, q)
    tl.store(s_ptr + row, scale)


def gate_perm_quant(
    attn_recv: torch.Tensor,
    gate: torch.Tensor,
    perm: torch.Tensor,
    h_local: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ws, rows, _, _ = attn_recv.shape
    num_heads = gate.shape[1]
    total = num_heads * head_dim
    q = torch.empty(rows, total, dtype=torch.float8_e4m3fn, device=attn_recv.device)
    scales = torch.empty(rows, dtype=torch.float32, device=attn_recv.device)
    _gate_perm_quant_kernel[(rows,)](
        attn_recv,
        gate,
        perm,
        q,
        scales,
        rows,
        H_LOCAL=h_local,
        NUM_HEADS=num_heads,
        D=head_dim,
        BLOCK=1024,
        num_warps=4,
    )
    return q, scales


@triton.jit
def _gate_perm_bf16_kernel(
    recv_ptr,
    g_ptr,
    perm_ptr,
    out_ptr,
    T_LOCAL,
    H_LOCAL: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    N_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // N_BLOCKS
    blk_h = pid % N_BLOCKS
    orig = tl.load(perm_ptr + row).to(tl.int64)
    h = blk_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h < NUM_HEADS
    d = tl.arange(0, BLOCK_D)
    d_mask = d < D
    rank = h // H_LOCAL
    local = h % H_LOCAL
    recv_base = (
        rank[:, None] * (T_LOCAL * H_LOCAL * D)
        + orig * (H_LOCAL * D)
        + local[:, None] * D
        + d[None, :]
    )
    mask = h_mask[:, None] & d_mask[None, :]
    x = tl.load(recv_ptr + recv_base, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + row * NUM_HEADS + h, mask=h_mask, other=0.0).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-gv)))[:, None]
    y = (x * gate).to(tl.bfloat16)
    out_base = row * (NUM_HEADS * D) + h[:, None] * D + d[None, :]
    tl.store(out_ptr + out_base, y, mask=mask)


def gate_perm_bf16(
    attn_recv: torch.Tensor,
    gate: torch.Tensor,
    perm: torch.Tensor,
    h_local: int,
    head_dim: int,
) -> torch.Tensor:
    ws, rows, _, _ = attn_recv.shape
    num_heads = gate.shape[1]
    total = num_heads * head_dim
    out = torch.empty(rows, total, dtype=torch.bfloat16, device=attn_recv.device)
    block_h = 8
    n_blocks = triton.cdiv(num_heads, block_h)
    _gate_perm_bf16_kernel[(rows * n_blocks,)](
        attn_recv,
        gate,
        perm,
        out,
        rows,
        H_LOCAL=h_local,
        NUM_HEADS=num_heads,
        D=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        BLOCK_H=block_h,
        N_BLOCKS=n_blocks,
        num_warps=4,
    )
    return out


@triton.jit
def _swiglu_quant_single_kernel(
    gu_ptr,
    q_ptr,
    s_ptr,
    limit_ptr,
    F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    limit = tl.load(limit_ptr)
    offs = tl.arange(0, BLOCK_F)
    mask = offs < F
    if row < limit:
        base = gu_ptr + row * (2 * F)
        g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        lin = tl.load(base + F + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.minimum(g, 7.0)
        lin = tl.minimum(tl.maximum(lin, -7.0), 7.0)
        v = g * (1.0 / (1.0 + tl.exp(-1.702 * g))) * (lin + 1.0)
        vf = v.to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(vf), axis=0), 1e-12)
        scale = amax / 448.0
        q = tl.minimum(tl.maximum(vf / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row * F + offs, q, mask=mask)
        tl.store(s_ptr + row, scale)
    else:
        tl.store(q_ptr + row * F + offs, tl.zeros((BLOCK_F,), dtype=tl.float8e4nv), mask=mask)
        tl.store(s_ptr + row, 1.0)


@triton.jit
def _swiglu_quant_loop_kernel(
    gu_ptr,
    q_ptr,
    s_ptr,
    limit_ptr,
    F: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    limit = tl.load(limit_ptr)
    if row < limit:
        base = gu_ptr + row * (2 * F)
        amax = 0.0
        for start in tl.static_range(0, F, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < F
            g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            lin = tl.load(base + F + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.minimum(g, 7.0)
            lin = tl.minimum(tl.maximum(lin, -7.0), 7.0)
            v = g * (1.0 / (1.0 + tl.exp(-1.702 * g))) * (lin + 1.0)
            vf = v.to(tl.bfloat16).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(vf), axis=0))
        amax = tl.maximum(amax, 1e-12)
        scale = amax / 448.0
        for start in tl.static_range(0, F, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < F
            g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            lin = tl.load(base + F + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.minimum(g, 7.0)
            lin = tl.minimum(tl.maximum(lin, -7.0), 7.0)
            v = g * (1.0 / (1.0 + tl.exp(-1.702 * g))) * (lin + 1.0)
            vf = v.to(tl.bfloat16).to(tl.float32)
            q = tl.minimum(tl.maximum(vf / scale, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(q_ptr + row * F + offs, q, mask=mask)
        tl.store(s_ptr + row, scale)
    else:
        for start in tl.static_range(0, F, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < F
            tl.store(q_ptr + row * F + offs, tl.zeros((BLOCK,), dtype=tl.float8e4nv), mask=mask)
        tl.store(s_ptr + row, 1.0)


def swiglu_quant(gu: torch.Tensor, limit: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = gu.shape
    f = width // 2
    q = torch.empty(rows, f, dtype=torch.float8_e4m3fn, device=gu.device)
    scales = torch.empty(rows, dtype=torch.float32, device=gu.device)
    if limit is None:
        limit = torch.tensor([rows], dtype=torch.int32, device=gu.device)
    if f <= 2048:
        block = triton.next_power_of_2(f)
        _swiglu_quant_single_kernel[(rows,)](
            gu,
            q,
            scales,
            limit,
            F=f,
            BLOCK_F=block,
            num_warps=4,
        )
    else:
        _swiglu_quant_loop_kernel[(rows,)](
            gu,
            q,
            scales,
            limit,
            F=f,
            BLOCK=2048,
            num_warps=4,
        )
    return q, scales


@triton.jit
def _swiglu_bf16_kernel(
    gu_ptr,
    out_ptr,
    F: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // N_BLOCKS
    blk = pid % N_BLOCKS
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < F
    base = gu_ptr + row * (2 * F)
    g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    lin = tl.load(base + F + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.minimum(g, 7.0)
    lin = tl.minimum(tl.maximum(lin, -7.0), 7.0)
    v = g * (1.0 / (1.0 + tl.exp(-1.702 * g))) * (lin + 1.0)
    tl.store(out_ptr + row * F + offs, v.to(tl.bfloat16), mask=mask)


def swiglu_bf16(gu: torch.Tensor) -> torch.Tensor:
    rows, width = gu.shape
    f = width // 2
    out = torch.empty(rows, f, dtype=torch.bfloat16, device=gu.device)
    if rows == 0:
        return out
    block = 1024
    n_blocks = triton.cdiv(f, block)
    _swiglu_bf16_kernel[(rows * n_blocks,)](
        gu,
        out,
        F=f,
        N_BLOCKS=n_blocks,
        BLOCK=block,
        num_warps=4,
    )
    return out


@triton.jit
def _quant_gather_pad_kernel(
    x_ptr,
    src_ptr,
    q_ptr,
    s_ptr,
    HEAD_OFFSET,
    HEAD_STRIDE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(src_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    if tok >= 0:
        x = tl.load(x_ptr + tok * HEAD_STRIDE + HEAD_OFFSET + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
        scale = amax / 448.0
        q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row * D + offs, q, mask=mask)
        tl.store(s_ptr + row, scale)
    else:
        tl.store(q_ptr + row * D + offs, tl.zeros((BLOCK_D,), dtype=tl.float8e4nv), mask=mask)
        tl.store(s_ptr + row, 1.0)


def quant_gather_pad(
    x_global: torch.Tensor,
    head: int,
    src_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = src_tokens.shape[0]
    d = x_global.shape[-1]
    head_stride = x_global.shape[1] * d
    q = torch.empty(rows, d, dtype=torch.float8_e4m3fn, device=x_global.device)
    scales = torch.empty(rows, dtype=torch.float32, device=x_global.device)
    block = triton.next_power_of_2(d)
    _quant_gather_pad_kernel[(rows,)](
        x_global,
        src_tokens,
        q,
        scales,
        head * d,
        HEAD_STRIDE=head_stride,
        D=d,
        BLOCK_D=block,
        num_warps=4,
    )
    return q, scales


@triton.jit
def _moe_reduce_kernel(
    y_ptr,
    pos_ptr,
    probs_ptr,
    out_ptr,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    OUT_STRIDE,
    OUT_OFFSET,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        pos = tl.load(pos_ptr + row * TOP_K + k).to(tl.int64)
        w = tl.load(probs_ptr + row * TOP_K + k)
        yv = tl.load(y_ptr + pos * D + offs, mask=mask, other=0.0).to(tl.float32)
        acc += w * yv
    tl.store(out_ptr + row * OUT_STRIDE + OUT_OFFSET + offs, acc.to(tl.bfloat16), mask=mask)


def moe_reduce(
    y_pad: torch.Tensor,
    pos_by_assign: torch.Tensor,
    probs: torch.Tensor,
    out: torch.Tensor,
    head: int,
) -> None:
    rows, d = y_pad.shape[1], y_pad.shape[1]
    rows = probs.shape[0]
    top_k = probs.shape[1]
    out_stride = out.shape[1] * out.shape[2]
    out_offset = head * out.shape[2]
    block = triton.next_power_of_2(d)
    _moe_reduce_kernel[(rows,)](
        y_pad,
        pos_by_assign,
        probs,
        out,
        D=d,
        TOP_K=top_k,
        OUT_STRIDE=out_stride,
        OUT_OFFSET=out_offset,
        BLOCK_D=block,
        num_warps=4,
    )


@triton.jit
def _quant_rows_fp8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    xbase = x_ptr + row * K
    qbase = q_ptr + row * K
    amax = 0.0
    for start in tl.static_range(0, K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < K
        xv = tl.load(xbase + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xv), axis=0))
    amax = tl.maximum(amax, 1e-12)
    scale = amax / 448.0
    for start in tl.static_range(0, K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < K
        xv = tl.load(xbase + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(xv / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(qbase + offs, q, mask=mask)
    tl.store(s_ptr + row, scale)


def quant_rows_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    q = torch.empty(rows, cols, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(rows, dtype=torch.float32, device=x.device)
    _quant_rows_fp8_kernel[(rows,)](x, q, scales, K=cols, BLOCK=1024, num_warps=4)
    return q, scales


@triton.jit
def _router_topk_kernel(
    logits_ptr,
    bias_ptr,
    ids_ptr,
    probs_ptr,
    S,
    N_BLOCKS,
    route_scale,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = pid // N_BLOCKS
    pid_m = pid % N_BLOCKS
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < S
    eoffs = tl.arange(0, BLOCK_E)
    emask = eoffs < E
    base = (h * S + rows[:, None]) * E + eoffs[None, :]
    mask = rmask[:, None] & emask[None, :]
    logits = tl.load(logits_ptr + base, mask=mask, other=-float("inf")).to(tl.float32)
    scores = tl.sigmoid(logits)
    bias = tl.load(bias_ptr + h * E + eoffs, mask=emask, other=0.0).to(tl.float32)
    biased = tl.where(mask, scores + bias[None, :], -float("inf"))
    koffs = tl.arange(0, K)
    sel = tl.zeros((BLOCK_M, K), dtype=tl.float32)
    out_row = h * S + rows
    for k in tl.static_range(K):
        idx = tl.argmax(biased, axis=1)
        score_sel = tl.sum(tl.where(eoffs[None, :] == idx[:, None], scores, 0.0), axis=1)
        sel = tl.where(koffs[None, :] == k, score_sel[:, None], sel)
        tl.store(ids_ptr + out_row * K + k, idx.to(tl.int32), mask=rmask)
        biased = tl.where(eoffs[None, :] == idx[:, None], -float("inf"), biased)
    tot = tl.maximum(tl.sum(sel, axis=1), 1e-12)
    probs = sel / tot[:, None] * route_scale
    out_off = out_row[:, None] * K + koffs[None, :]
    tl.store(probs_ptr + out_off, probs, mask=rmask[:, None])


def router_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    lH, S, E = logits.shape
    ids = torch.empty((lH, S, top_k), dtype=torch.int32, device=logits.device)
    probs = torch.empty((lH, S, top_k), dtype=torch.float32, device=logits.device)
    if lH == 0 or S == 0:
        return probs, ids
    block_m = 8
    n_blocks = triton.cdiv(S, block_m)
    _router_topk_kernel[(lH * n_blocks,)](
        logits,
        bias,
        ids,
        probs,
        S,
        n_blocks,
        route_scale,
        E=E,
        K=top_k,
        BLOCK_M=block_m,
        BLOCK_E=triton.next_power_of_2(E),
        num_warps=4,
    )
    return probs, ids


@triton.jit
def _moe_group_offsets_kernel(
    counts_ptr,
    starts_ptr,
    ends_ptr,
    cursor_ptr,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid == 0:
        offs = tl.arange(0, BLOCK_E).to(tl.int64)
        mask = offs < E
        c = tl.load(counts_ptr + offs, mask=mask, other=0).to(tl.int64)
        p = ((c + 15) // 16) * 16
        en = tl.cumsum(p, axis=0)
        st = en - p
        tl.store(starts_ptr + offs, st.to(tl.int32), mask=mask)
        tl.store(ends_ptr + offs, en.to(tl.int32), mask=mask)
        tl.store(cursor_ptr + offs, st.to(tl.int32), mask=mask)


@triton.jit
def _moe_hist_kernel(
    ids_ptr,
    counts_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    e = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    tl.atomic_add(counts_ptr + e, 1, mask=mask, sem="relaxed")


def moe_histogram(ids_flat: torch.Tensor, counts: torch.Tensor) -> None:
    counts.zero_()
    n = ids_flat.numel()
    if n:
        _moe_hist_kernel[(triton.cdiv(n, 4096),)](
            ids_flat,
            counts,
            n,
            BLOCK=4096,
            num_warps=8,
        )


@triton.jit
def _moe_dispatch_quant_kernel(
    x_ptr,
    ids_ptr,
    starts_ptr,
    counts_ptr,
    ends_ptr,
    cursor_ptr,
    q_ptr,
    s_ptr,
    pos_ptr,
    M,
    N_MAIN,
    HEAD_OFFSET,
    HEAD_STRIDE: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_D: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    dmask = offs < D
    if pid < N_MAIN:
        for r in tl.static_range(R):
            a = pid * R + r
            if a < M:
                e = tl.load(ids_ptr + a).to(tl.int64)
                dst = tl.atomic_add(cursor_ptr + e, 1).to(tl.int64)
                tok = a // K
                xv = tl.load(x_ptr + tok * HEAD_STRIDE + HEAD_OFFSET + offs, mask=dmask, other=0.0).to(tl.float32)
                amax = tl.maximum(tl.max(tl.abs(xv), axis=0), 1e-12)
                scale = amax / 448.0
                qv = tl.minimum(tl.maximum(xv / scale, -448.0), 448.0).to(tl.float8e4nv)
                tl.store(q_ptr + dst * D + offs, qv, mask=dmask)
                tl.store(s_ptr + dst, scale)
                tl.store(pos_ptr + a, dst)
    else:
        e = pid - N_MAIN
        if e < E:
            st = tl.load(starts_ptr + e).to(tl.int64)
            n = tl.load(counts_ptr + e).to(tl.int64)
            en = tl.load(ends_ptr + e).to(tl.int64)
            for row in range(st + n, en):
                tl.store(q_ptr + row * D + offs, tl.zeros((BLOCK_D,), dtype=tl.float8e4nv), mask=dmask)
                tl.store(s_ptr + row, 1.0)


def moe_dispatch_quant(
    x_global: torch.Tensor,
    ids: torch.Tensor,
    head: int,
    num_experts: int,
    scratch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    S, K = ids.shape
    M = S * K
    d = x_global.shape[-1]
    storage = M + 15 * num_experts
    q = scratch["q"][:storage]
    scales = scratch["s"][:storage]
    pos = scratch["pos"][:M]
    starts = scratch["starts"][:num_experts]
    ends = scratch["ends"][:num_experts]
    cursor = scratch["cursor"][:num_experts]
    flat = ids.reshape(-1)
    counts = scratch.get("counts")
    if counts is None or counts.numel() < num_experts:
        counts = torch.empty(num_experts, dtype=torch.int32, device=ids.device)
        scratch["counts"] = counts
    else:
        counts = counts[:num_experts]
    moe_histogram(flat, counts)
    block_e = triton.next_power_of_2(num_experts)
    _moe_group_offsets_kernel[(1,)](
        counts,
        starts,
        ends,
        cursor,
        E=num_experts,
        BLOCK_E=block_e,
        num_warps=4,
    )
    R = 4
    n_main = triton.cdiv(M, R)
    _moe_dispatch_quant_kernel[(n_main + num_experts,)](
        x_global,
        flat,
        starts,
        counts,
        ends,
        cursor,
        q,
        scales,
        pos,
        M,
        n_main,
        head * d,
        HEAD_STRIDE=x_global.shape[1] * d,
        D=d,
        K=K,
        E=num_experts,
        BLOCK_D=triton.next_power_of_2(d),
        R=R,
        num_warps=2,
    )
    return q, scales, pos.view(S, K), ends


@triton.jit
def _head_quant_pack_kernel(
    heads_ptr,
    q_ptr,
    meta_ptr,
    S_LOCAL,
    NUM_HEADS: tl.constexpr,
    H_LOCAL: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BM: tl.constexpr,
    META_STRIDE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_t = pid // NUM_HEADS
    head = pid % NUM_HEADS
    rows = pid_t * BM + tl.arange(0, BM)
    rmask = rows < S_LOCAL
    offs = tl.arange(0, BLOCK_D)
    dmask = offs < D
    mask = rmask[:, None] & dmask[None, :]
    x = tl.load(
        heads_ptr + (rows[:, None] * NUM_HEADS + head) * D + offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0).to(tl.float8e4nv)
    rank = head // H_LOCAL
    local = head % H_LOCAL
    out_row = (rank * S_LOCAL + rows) * H_LOCAL + local
    tl.store(q_ptr + out_row[:, None] * D + offs[None, :], q, mask=mask)
    tl.store(
        meta_ptr + out_row * META_STRIDE,
        scale.to(tl.int32, bitcast=True),
        mask=rmask,
    )


def head_quant_pack(
    heads: torch.Tensor,
    ws: int,
    top_k: int,
    meta_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    s, num_heads, d = heads.shape
    h_local = num_heads // ws
    meta_stride = 1 + 2 * top_k
    q = torch.empty((ws, s, h_local, d), dtype=torch.float8_e4m3fn, device=heads.device)
    if meta_out is None:
        meta_out = torch.empty((ws, s, h_local, meta_stride), dtype=torch.int32, device=heads.device)
    if s and num_heads:
        bm = 4
        _head_quant_pack_kernel[(triton.cdiv(s, bm) * num_heads,)](
            heads,
            q,
            meta_out,
            s,
            NUM_HEADS=num_heads,
            H_LOCAL=h_local,
            D=d,
            BLOCK_D=triton.next_power_of_2(d),
            BM=bm,
            META_STRIDE=meta_stride,
            num_warps=4,
        )
    return q, meta_out


@triton.jit
def _router_topk_pack_kernel(
    logits_ptr,
    bias_ptr,
    meta_ptr,
    S_LOCAL,
    N_BLOCKS,
    route_scale,
    E: tl.constexpr,
    K: tl.constexpr,
    H_LOCAL: tl.constexpr,
    META_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = pid // N_BLOCKS
    pid_m = pid % N_BLOCKS
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < S_LOCAL
    eoffs = tl.arange(0, BLOCK_E)
    emask = eoffs < E
    base = (h * S_LOCAL + rows[:, None]) * E + eoffs[None, :]
    mask = rmask[:, None] & emask[None, :]
    logits = tl.load(logits_ptr + base, mask=mask, other=-float("inf")).to(tl.float32)
    scores = tl.sigmoid(logits)
    bias = tl.load(bias_ptr + h * E + eoffs, mask=emask, other=0.0).to(tl.float32)
    biased = tl.where(mask, scores + bias[None, :], -float("inf"))
    koffs = tl.arange(0, K)
    sel = tl.zeros((BLOCK_M, K), dtype=tl.float32)
    rank = h // H_LOCAL
    local = h % H_LOCAL
    meta_row = ((rank * S_LOCAL + rows) * H_LOCAL + local) * META_STRIDE
    for k in tl.static_range(K):
        idx = tl.argmax(biased, axis=1)
        score_sel = tl.sum(tl.where(eoffs[None, :] == idx[:, None], scores, 0.0), axis=1)
        sel = tl.where(koffs[None, :] == k, score_sel[:, None], sel)
        tl.store(meta_ptr + meta_row + 1 + k, idx.to(tl.int32), mask=rmask)
        biased = tl.where(eoffs[None, :] == idx[:, None], -float("inf"), biased)
    tot = tl.maximum(tl.sum(sel, axis=1), 1e-12)
    probs = sel / tot[:, None] * route_scale
    tl.store(
        meta_ptr + meta_row[:, None] + 1 + K + koffs[None, :],
        probs.to(tl.int32, bitcast=True),
        mask=rmask[:, None],
    )


def router_topk_packed(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    h_local: int,
    meta_out: torch.Tensor,
    meta_stride: int,
) -> None:
    num_heads, s, e = logits.shape
    if num_heads == 0 or s == 0:
        return
    block_m = 8
    n_blocks = triton.cdiv(s, block_m)
    _router_topk_pack_kernel[(num_heads * n_blocks,)](
        logits,
        bias,
        meta_out,
        s,
        n_blocks,
        route_scale,
        E=e,
        K=top_k,
        H_LOCAL=h_local,
        META_STRIDE=meta_stride,
        BLOCK_M=block_m,
        BLOCK_E=triton.next_power_of_2(e),
        num_warps=4,
    )


@triton.jit
def _moe_unpack_meta_kernel(
    meta_ptr,
    xs_ptr,
    ids_ptr,
    probs_ptr,
    S_LOCAL,
    N_T,
    WS: tl.constexpr,
    H_LOCAL: tl.constexpr,
    K: tl.constexpr,
    META_STRIDE: tl.constexpr,
    BK: tl.constexpr,
    BT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lh = pid % H_LOCAL
    tmp = pid // H_LOCAL
    pid_t = tmp % N_T
    src = tmp // N_T
    toks = pid_t * BT + tl.arange(0, BT)
    tmask = toks < S_LOCAL
    ks = tl.arange(0, BK)
    kmask = ks < K
    gtok = src * S_LOCAL + toks
    meta_off = (gtok * H_LOCAL + lh) * META_STRIDE
    sc_bits = tl.load(meta_ptr + meta_off, mask=tmask, other=0)
    tl.store(
        xs_ptr + gtok * H_LOCAL + lh,
        sc_bits.to(tl.float32, bitcast=True),
        mask=tmask,
    )
    mask = tmask[:, None] & kmask[None, :]
    ids = tl.load(meta_ptr + meta_off[:, None] + 1 + ks[None, :], mask=mask, other=0)
    prob_bits = tl.load(
        meta_ptr + meta_off[:, None] + 1 + K + ks[None, :],
        mask=mask,
        other=0,
    )
    out_off = (lh * (WS * S_LOCAL) + gtok[:, None]) * K + ks[None, :]
    tl.store(ids_ptr + out_off, ids, mask=mask)
    tl.store(probs_ptr + out_off, prob_bits.to(tl.float32, bitcast=True), mask=mask)


def moe_unpack_meta(
    meta_recv: torch.Tensor,
    xs: torch.Tensor,
    ids: torch.Tensor,
    probs: torch.Tensor,
    s_local: int,
    ws: int,
    h_local: int,
    top_k: int,
    meta_stride: int,
) -> None:
    if s_local == 0 or h_local == 0:
        return
    bt = 64
    n_t = triton.cdiv(s_local, bt)
    _moe_unpack_meta_kernel[(ws * n_t * h_local,)](
        meta_recv,
        xs,
        ids,
        probs,
        s_local,
        n_t,
        WS=ws,
        H_LOCAL=h_local,
        K=top_k,
        META_STRIDE=meta_stride,
        BK=triton.next_power_of_2(top_k),
        BT=bt,
        num_warps=2,
    )


@triton.jit
def _moe_dispatch_prequant_kernel(
    xq_ptr,
    xs_ptr,
    ids_ptr,
    starts_ptr,
    counts_ptr,
    ends_ptr,
    cursor_ptr,
    q_ptr,
    s_ptr,
    pos_ptr,
    M,
    N_MAIN,
    HEAD_Q_OFFSET,
    HEAD_S_OFFSET,
    XQ_ROW_STRIDE: tl.constexpr,
    XS_ROW_STRIDE: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_D: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    dmask = offs < D
    if pid < N_MAIN:
        for r in tl.static_range(R):
            a = pid * R + r
            if a < M:
                e = tl.load(ids_ptr + a).to(tl.int64)
                dst = tl.atomic_add(cursor_ptr + e, 1).to(tl.int64)
                tok = a // K
                xv = tl.load(xq_ptr + tok * XQ_ROW_STRIDE + HEAD_Q_OFFSET + offs, mask=dmask, other=0.0)
                sv = tl.load(xs_ptr + tok * XS_ROW_STRIDE + HEAD_S_OFFSET)
                tl.store(q_ptr + dst * D + offs, xv, mask=dmask)
                tl.store(s_ptr + dst, sv)
                tl.store(pos_ptr + a, dst)
    else:
        e = pid - N_MAIN
        if e < E:
            st = tl.load(starts_ptr + e).to(tl.int64)
            n = tl.load(counts_ptr + e).to(tl.int64)
            en = tl.load(ends_ptr + e).to(tl.int64)
            for row in range(st + n, en):
                tl.store(q_ptr + row * D + offs, tl.zeros((BLOCK_D,), dtype=tl.float8e4nv), mask=dmask)
                tl.store(s_ptr + row, 1.0)


def moe_dispatch_prequant(
    xq: torch.Tensor,
    xscale: torch.Tensor,
    ids: torch.Tensor,
    head: int,
    num_experts: int,
    scratch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    S, K = ids.shape
    M = S * K
    d = xq.shape[-1]
    storage = M + 15 * num_experts
    q = scratch["q"][:storage]
    scales = scratch["s"][:storage]
    pos = scratch["pos"][:M]
    starts = scratch["starts"][:num_experts]
    ends = scratch["ends"][:num_experts]
    cursor = scratch["cursor"][:num_experts]
    counts = scratch.get("counts")
    if counts is None or counts.numel() < num_experts:
        counts = torch.empty(num_experts, dtype=torch.int32, device=ids.device)
        scratch["counts"] = counts
    else:
        counts = counts[:num_experts]
    flat = ids.reshape(-1)
    moe_histogram(flat, counts)
    block_e = triton.next_power_of_2(num_experts)
    _moe_group_offsets_kernel[(1,)](
        counts,
        starts,
        ends,
        cursor,
        E=num_experts,
        BLOCK_E=block_e,
        num_warps=4,
    )
    R = 4
    n_main = triton.cdiv(M, R)
    _moe_dispatch_prequant_kernel[(n_main + num_experts,)](
        xq,
        xscale,
        flat,
        starts,
        counts,
        ends,
        cursor,
        q,
        scales,
        pos,
        M,
        n_main,
        head * d,
        head,
        XQ_ROW_STRIDE=xq.shape[1] * d,
        XS_ROW_STRIDE=xscale.shape[1],
        D=d,
        K=K,
        E=num_experts,
        BLOCK_D=triton.next_power_of_2(d),
        R=R,
        num_warps=2,
    )
    return q, scales, pos.view(S, K), ends


@triton.jit
def _mhc_proj_splitk_kernel(
    flat_ptr,
    whi_ptr,
    wlo_ptr,
    ph_ptr,
    pss_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    K_PER: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_m = pid // SPLIT_K
    pid_s = pid % SPLIT_K
    rows = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    rmask = rows < M
    n = tl.arange(0, BN).to(tl.int64)
    nmask = n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    ss = tl.zeros((BM,), dtype=tl.float32)
    k_start = pid_s * K_PER
    for k0 in range(0, K_PER, BK):
        k = k_start + k0 + tl.arange(0, BK).to(tl.int64)
        if EVEN:
            amask = rmask[:, None]
            wmask = nmask[None, :]
        else:
            k_end = tl.minimum(k_start + K_PER, K)
            kmask = k < k_end
            amask = rmask[:, None] & kmask[None, :]
            wmask = kmask[:, None] & nmask[None, :]
        a = tl.load(flat_ptr + rows[:, None] * K + k[None, :], mask=amask, other=0.0)
        af = a.to(tl.float32)
        ss += tl.sum(af * af, axis=1)
        w_off = k[:, None] * N + n[None, :]
        whi = tl.load(whi_ptr + w_off, mask=wmask, other=0.0)
        wlo = tl.load(wlo_ptr + w_off, mask=wmask, other=0.0)
        acc = tl.dot(a, whi, acc=acc)
        acc = tl.dot(a, wlo, acc=acc)
    pidx = rows[:, None] * (N * SPLIT_K) + n[None, :] * SPLIT_K + pid_s
    tl.store(ph_ptr + pidx, acc, mask=rmask[:, None] & nmask[None, :])
    tl.store(pss_ptr + rows * SPLIT_K + pid_s, ss, mask=rmask)


@triton.jit
def _mhc_reduce_kernel(
    ph_ptr,
    pss_ptr,
    h_ptr,
    inv_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, BN).to(tl.int64)
    nmask = n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(ph_ptr + row * (N * SPLIT_K) + n * SPLIT_K + s, mask=nmask, other=0.0)
    ss = 0.0
    for s in tl.static_range(SPLIT_K):
        ss += tl.load(pss_ptr + row * SPLIT_K + s)
    inv = tl.rsqrt(ss / K + EPS)
    tl.store(h_ptr + row * N + n, acc, mask=nmask)
    tl.store(inv_ptr + row, inv)


def mhc_proj_splitk(
    flat: torch.Tensor,
    whi_t: torch.Tensor,
    wlo_t: torch.Tensor,
    ph: torch.Tensor,
    pss: torch.Tensor,
    h_out: torch.Tensor,
    inv_out: torch.Tensor,
    split_k: int,
    eps: float = 1e-6,
) -> None:
    rows, k = flat.shape
    if rows == 0:
        return
    n = h_out.shape[-1]
    bm = 64
    bk = 128
    bn = triton.next_power_of_2(n)
    k_per = (k + split_k - 1) // split_k
    even = (k % (split_k * bk)) == 0
    _mhc_proj_splitk_kernel[(triton.cdiv(rows, bm) * split_k,)](
        flat,
        whi_t,
        wlo_t,
        ph,
        pss,
        rows,
        K=k,
        N=n,
        BN=bn,
        BM=bm,
        BK=bk,
        SPLIT_K=split_k,
        K_PER=k_per,
        EVEN=even,
        num_warps=4,
        num_stages=2,
    )
    _mhc_reduce_kernel[(rows,)](
        ph,
        pss,
        h_out,
        inv_out,
        rows,
        K=k,
        N=n,
        SPLIT_K=split_k,
        BN=bn,
        EPS=eps,
        num_warps=1,
    )
