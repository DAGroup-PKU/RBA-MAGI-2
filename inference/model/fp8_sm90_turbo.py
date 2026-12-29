"""Hopper SM90 native W8A8 FP8 execution for MAGI-2.

Dense :class:`GroupedLinear` weights are ZeRO-sharded over the whole layer and fetched with a double-buffered
``all_gather_into_tensor`` that runs on a dedicated CUDA stream, overlapping the gather for layer ``i + 2``
with layer ``i + 1`` computation.  Dense blocks that need BF16 parity stay in BF16; the remaining dense blocks
use E4M3 wgmma GEMMs.  Routed MoE experts are expert-parallel (EP=8) and run through PyTorch's SM90 CUTLASS
grouped FP8 GEMM (``torch._scaled_grouped_mm``) with token buckets padded to the hardware's 16-row alignment.

Resident 40-layer weights stay within the 8xH100 budget; transient full-layer dense buffers live in a reusable
two-slot scratch pool so they are never counted as resident weights and peak allocation stays below 72 GiB.
Ulysses context-parallel exchanges and MoE expert dispatch/combine use packed per-row E4M3 all-to-all payloads,
halving inter-rank communication while preserving the unquantized routing decisions.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from inference.infra import parallel
from inference.model.magi2 import (
    NUM_MODALITY,
    Attention,
    GroupedLinear,
    HyperConnection,
    MLP,
    MoELayer,
    MultiHeadMoE,
    TransformerLayer,
    ForwardContext,
    apply_rope,
    attention_with_sinks,
    rms_norm,
    swiglu7,
)

_FP8_MAX = 448.0
_FP8_MIN_SCALE = 1e-12 / _FP8_MAX
_FP8_DTYPE = torch.float8_e4m3fn
_GROUP_ALIGN = 16
_HAS_CUDNN_ATTN = hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention")

# Accuracy-driven precision policy for dense blocks and Ulysses / MoE all-to-all compression.
_A2A_ATTN_MIN_LAYER = 4
_A2A_MOE_COMBINE_MIN_LAYER = 4
_ATTN_QKV_FP8_MIN_LAYER = 4
_ATTN_PROJ_FP8_MIN_LAYER = 24
_MOE_SPLIT_MERGE_FP8_MIN_LAYER = 4
_MLP_FP8_LAYERS = (38, 39)
_RESIDENT_DENSE_LAYERS = (0, 1, 38, 39)


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _quant_rows_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K).to(tl.int64)
    mask = offs < K
    x = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.maximum(tl.minimum(x / scale, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(q_ptr + row * K + offs, q, mask=mask)
    tl.store(s_ptr + row, scale)


@triton.jit
def _rmsnorm_modality_bf16_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    SIZE0,
    SIZE1,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EPS: tl.constexpr,
    HAS_MODALITY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    m = 0
    if HAS_MODALITY:
        m = tl.where(row < SIZE0, 0, tl.where(row < SIZE0 + SIZE1, 1, 2))
    ss = tl.zeros((1,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        mask = ks < K
        x = tl.load(x_ptr + row * K + ks, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    rr = tl.rsqrt(ss / K + EPS)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        mask = ks < K
        x = tl.load(x_ptr + row * K + ks, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + m * K + ks, mask=mask, other=0.0)
        tl.store(out_ptr + row * K + ks, (x * rr * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _swiglu7_quant_kernel(
    gu_ptr,
    q_ptr,
    s_ptr,
    limit_ptr,
    F: tl.constexpr,
    BLOCK_F: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_F).to(tl.int64)
    mask = offs < F
    base = row * (2 * F)
    gate = tl.load(gu_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    linear = tl.load(gu_ptr + base + F + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.minimum(gate, 7.0)
    linear = tl.maximum(tl.minimum(linear, 7.0), -7.0)
    hidden = gate * tl.sigmoid(1.702 * gate) * (linear + 1.0)
    # Match the reference's fp32 SwiGLU followed by a cast back to the activation dtype before FP8 quant.
    hidden = hidden.to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(hidden), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.maximum(tl.minimum(hidden / scale, 448.0), -448.0).to(tl.float8e4nv)
    if HAS_LIMIT:
        valid = row < tl.load(limit_ptr).to(tl.int64)
        q = tl.where(valid, q, 0)
        scale = tl.where(valid, scale, 0.0)
    tl.store(q_ptr + row * F + offs, q, mask=mask)
    tl.store(s_ptr + row, scale)


@triton.jit
def _dequant_rows_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    q = tl.load(q_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(s_ptr + row).to(tl.float32)
    tl.store(out_ptr + row * D + offs, (q * scale).to(tl.bfloat16), mask=mask)


@triton.jit
def _expert_reduce_kernel(
    out_pad_ptr,
    dest_ptr,
    w_ptr,
    out_ptr,
    L: tl.constexpr,
    LH: tl.constexpr,
    TOP_K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = row // L
    token = row % L
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base = row * TOP_K
    for k in tl.static_range(0, TOP_K):
        slot = tl.load(dest_ptr + base + k).to(tl.int64)
        val = tl.load(out_pad_ptr + slot * D + offs, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(w_ptr + base + k).to(tl.float32)
        acc += val * weight
    # out layout is [L, LH, D]
    out_base = (token * LH + head) * D
    tl.store(out_ptr + out_base + offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _expert_reduce_pack_kernel(
    out_pad_ptr,
    dest_ptr,
    w_ptr,
    send_u8_ptr,
    send_i32_ptr,
    L: tl.constexpr,
    LH: tl.constexpr,
    TOP_K: tl.constexpr,
    D: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = row // L
    token = row % L
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base = row * TOP_K
    for k in tl.static_range(0, TOP_K):
        slot = tl.load(dest_ptr + base + k).to(tl.int64)
        val = tl.load(out_pad_ptr + slot * D + offs, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(w_ptr + base + k).to(tl.float32)
        acc += val * weight
    x = acc.to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.maximum(tl.minimum(x / scale, 448.0), -448.0).to(tl.float8e4nv)
    out_row = token * LH + head
    tl.store(send_u8_ptr + out_row * (WORDS * 4) + offs, tl.cast(q, tl.uint8, bitcast=True), mask=mask)
    tl.store(send_i32_ptr + out_row * WORDS + (WORDS - 1), tl.cast(scale, tl.int32, bitcast=True))


@triton.jit
def _mhc_rms_kernel(
    x_ptr,
    out_ptr,
    T,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    rmask = rows < T
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        mask = rmask[:, None] & (ks[None, :] < K)
        x = tl.load(x_ptr + rows[:, None] * K + ks[None, :], mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=1)
    rrms = tl.rsqrt(ss / K + 1e-6)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        mask = rmask[:, None] & (ks[None, :] < K)
        x = tl.load(x_ptr + rows[:, None] * K + ks[None, :], mask=mask, other=0.0).to(tl.float32)
        y = x * rrms[:, None]
        tl.store(out_ptr + rows[:, None] * K + ks[None, :], y, mask=mask)


@triton.jit
def _mhc_rms_full_kernel(
    x_ptr,
    out_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K).to(tl.int64)
    mask = offs < K
    x = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / K + 1e-6)
    tl.store(out_ptr + row * K + offs, x * rrms, mask=mask)


@triton.jit
def _mhc_act_mix_kernel(
    h_ptr,
    bias_ptr,
    s_ptr,
    post_ptr,
    m_ptr,
    mixed_ptr,
    T,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # MAGI-2 uses four mHC streams: h = [pre(4) | post(4) | res(4 x 4)].
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    rmask = rows < T
    r4 = tl.arange(0, 4)
    r16 = tl.arange(0, 16)
    pre = tl.load(h_ptr + rows[:, None] * 24 + r4[None, :], mask=rmask[:, None], other=0.0)
    pre += tl.load(bias_ptr + r4)[None, :]
    post = tl.load(h_ptr + rows[:, None] * 24 + 4 + r4[None, :], mask=rmask[:, None], other=0.0)
    post += tl.load(bias_ptr + 4 + r4)[None, :]
    res = tl.load(h_ptr + rows[:, None] * 24 + 8 + r16[None, :], mask=rmask[:, None], other=0.0)
    res += tl.load(bias_ptr + 8 + r16)[None, :]
    pre_act = (1.0 / (1.0 + tl.exp(-pre))).to(tl.bfloat16)
    post_act = (2.0 / (1.0 + tl.exp(-post))).to(tl.bfloat16)

    res3 = tl.reshape(res, (BLOCK_T, 4, 4))
    mx = tl.max(res3, axis=2, keep_dims=True)
    e = tl.exp(res3 - mx)
    m = e / tl.sum(e, axis=2, keep_dims=True) + EPS
    for _ in range(20):
        m = m / (tl.sum(m, axis=1, keep_dims=True) + EPS)
        m = m / (tl.sum(m, axis=2, keep_dims=True) + EPS)

    tl.store(post_ptr + rows[:, None] * 4 + r4[None, :], post_act, mask=rmask[:, None])
    tl.store(
        m_ptr + rows[:, None] * 16 + r16[None, :],
        tl.reshape(m, (BLOCK_T, 16)).to(tl.bfloat16),
        mask=rmask[:, None],
    )

    pa = pre_act.to(tl.float32)
    a0 = tl.sum(tl.where(r4 == 0, pa, 0.0), axis=1)
    a1 = tl.sum(tl.where(r4 == 1, pa, 0.0), axis=1)
    a2 = tl.sum(tl.where(r4 == 2, pa, 0.0), axis=1)
    a3 = tl.sum(tl.where(r4 == 3, pa, 0.0), axis=1)
    for c0 in range(0, C, BLOCK_C):
        cs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
        cmask = cs < C
        base = rows[:, None] * (4 * C) + cs[None, :]
        mask = rmask[:, None] & cmask[None, :]
        x0 = tl.load(s_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(s_ptr + base + C, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(s_ptr + base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(s_ptr + base + 3 * C, mask=mask, other=0.0).to(tl.float32)
        acc = a0[:, None] * x0 + a1[:, None] * x1 + a2[:, None] * x2 + a3[:, None] * x3
        tl.store(mixed_ptr + rows[:, None] * C + cs[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_post_kernel(
    s_ptr,
    out_ptr,
    hpost_ptr,
    m_ptr,
    dst_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    cmask = cs < C
    outv = tl.load(out_ptr + row * C + cs, mask=cmask, other=0.0).to(tl.float32)
    r4 = tl.arange(0, 4)
    r16 = tl.arange(0, 16)
    hp = tl.load(hpost_ptr + row * 4 + r4).to(tl.float32)
    mm = tl.load(m_ptr + row * 16 + r16).to(tl.float32)
    s0 = tl.load(s_ptr + (row * 4 + 0) * C + cs, mask=cmask, other=0.0).to(tl.float32)
    s1 = tl.load(s_ptr + (row * 4 + 1) * C + cs, mask=cmask, other=0.0).to(tl.float32)
    s2 = tl.load(s_ptr + (row * 4 + 2) * C + cs, mask=cmask, other=0.0).to(tl.float32)
    s3 = tl.load(s_ptr + (row * 4 + 3) * C + cs, mask=cmask, other=0.0).to(tl.float32)
    for i in tl.static_range(0, 4):
        m0 = tl.sum(tl.where(r16 == i * 4 + 0, mm, 0.0), axis=0)
        m1 = tl.sum(tl.where(r16 == i * 4 + 1, mm, 0.0), axis=0)
        m2 = tl.sum(tl.where(r16 == i * 4 + 2, mm, 0.0), axis=0)
        m3 = tl.sum(tl.where(r16 == i * 4 + 3, mm, 0.0), axis=0)
        acc = m0 * s0 + m1 * s1 + m2 * s2 + m3 * s3
        acc += tl.sum(tl.where(r4 == i, hp, 0.0), axis=0) * outv
        tl.store(dst_ptr + (row * 4 + i) * C + cs, acc.to(tl.bfloat16), mask=cmask)


@triton.jit
def _mhc_post3_kernel(
    s_ptr,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    hpost_ptr,
    m_ptr,
    dst_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    cmask = cs < C
    idx = row * C + cs
    o0 = tl.load(out0_ptr + idx, mask=cmask, other=0.0).to(tl.float32)
    o1 = tl.load(out1_ptr + idx, mask=cmask, other=0.0).to(tl.float32)
    o2 = tl.load(out2_ptr + idx, mask=cmask, other=0.0).to(tl.float32)
    outv = (o0 + (o1 + o2).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    r4 = tl.arange(0, 4)
    r16 = tl.arange(0, 16)
    hp = tl.load(hpost_ptr + row * 4 + r4).to(tl.float32)
    mm = tl.load(m_ptr + row * 16 + r16).to(tl.float32)
    s0 = tl.load(s_ptr + (row * 4 + 0) * C + cs, mask=cmask, other=0.0).to(tl.float32)
    s1 = tl.load(s_ptr + (row * 4 + 1) * C + cs, mask=cmask, other=0.0).to(tl.float32)
    s2 = tl.load(s_ptr + (row * 4 + 2) * C + cs, mask=cmask, other=0.0).to(tl.float32)
    s3 = tl.load(s_ptr + (row * 4 + 3) * C + cs, mask=cmask, other=0.0).to(tl.float32)
    for i in tl.static_range(0, 4):
        m0 = tl.sum(tl.where(r16 == i * 4 + 0, mm, 0.0), axis=0)
        m1 = tl.sum(tl.where(r16 == i * 4 + 1, mm, 0.0), axis=0)
        m2 = tl.sum(tl.where(r16 == i * 4 + 2, mm, 0.0), axis=0)
        m3 = tl.sum(tl.where(r16 == i * 4 + 3, mm, 0.0), axis=0)
        acc = m0 * s0 + m1 * s1 + m2 * s2 + m3 * s3
        acc += tl.sum(tl.where(r4 == i, hp, 0.0), axis=0) * outv
        tl.store(dst_ptr + (row * 4 + i) * C + cs, acc.to(tl.bfloat16), mask=cmask)


@triton.jit
def _moe_route_atomic_kernel(
    flat_e_ptr,
    counter_ptr,
    dest_ptr,
    src_pad_ptr,
    M,
    L: tl.constexpr,
    LH: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idxs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idxs < M
    e = tl.load(flat_e_ptr + idxs, mask=mask, other=0).to(tl.int64)
    dest = tl.atomic_add(counter_ptr + e, 1, mask=mask).to(tl.int64)
    ht = idxs // TOP_K
    head = ht // L
    token = ht - head * L
    src = token * LH + head
    tl.store(dest_ptr + idxs, dest, mask=mask)
    tl.store(src_pad_ptr + dest, src, mask=mask)


@triton.jit
def _moe_scatter_kernel(
    order_ptr,
    expert_ptr,
    run_start_ptr,
    pad_start_ptr,
    dest_ptr,
    src_ptr,
    M,
    L: tl.constexpr,
    LH: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idxs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idxs < M
    j = tl.load(order_ptr + idxs, mask=mask, other=0).to(tl.int64)
    e = tl.load(expert_ptr + j, mask=mask, other=0).to(tl.int64)
    run_start = tl.load(run_start_ptr + e, mask=mask, other=0).to(tl.int64)
    pad_start = tl.load(pad_start_ptr + e, mask=mask, other=0).to(tl.int64)
    dest = pad_start + (idxs - run_start)
    ht = j // TOP_K
    head = ht // L
    token = ht - head * L
    src = token * LH + head
    tl.store(dest_ptr + j, dest, mask=mask)
    tl.store(src_ptr + dest, src, mask=mask)


@triton.jit
def _topk_router_kernel(
    scores_ptr,
    bias_ptr,
    ids_ptr,
    S,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = row // S
    eoffs = tl.arange(0, BLOCK_E)
    emask = eoffs < E
    scores = tl.load(scores_ptr + row * E + eoffs, mask=emask, other=0.0)
    bias = tl.load(bias_ptr + head * E + eoffs, mask=emask, other=0.0)
    remaining = tl.where(emask, scores + bias, -float("inf"))
    for k in tl.static_range(0, TOP_K):
        max_val = tl.max(remaining, axis=0)
        arg = tl.min(tl.where(remaining == max_val, eoffs, E))
        tl.store(ids_ptr + row * TOP_K + k, arg.to(tl.int64))
        remaining = tl.where(eoffs == arg, -float("inf"), remaining)


@triton.jit
def _a2a_pack_s2h_kernel(
    x_ptr,
    send_u8_ptr,
    send_i32_ptr,
    S,
    H: tl.constexpr,
    WS: tl.constexpr,
    HD: tl.constexpr,
    D: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row // H
    head = row - token * H
    dst = head // HD
    lh = head - dst * HD
    out_row = (dst * S + token) * HD + lh
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.maximum(tl.minimum(x / scale, 448.0), -448.0).to(tl.float8e4nv)
    q_u8 = tl.cast(q, tl.uint8, bitcast=True)
    tl.store(send_u8_ptr + out_row * (WORDS * 4) + offs, q_u8, mask=mask)
    scale_i32 = tl.cast(scale, tl.int32, bitcast=True)
    tl.store(send_i32_ptr + out_row * WORDS + (WORDS - 1), scale_i32)


@triton.jit
def _attn_norm_rope_pack_s2h_kernel(
    qkv_ptr,
    w_ptr,
    rope_ptr,
    perm_ptr,
    send_u8_ptr,
    send_i32_ptr,
    S,
    SIZE0,
    SIZE1,
    H_TOTAL: tl.constexpr,
    HD: tl.constexpr,
    H_ALL: tl.constexpr,
    PART_OFF: tl.constexpr,
    QKV_OFF: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    D: tl.constexpr,
    ROPE_HALF: tl.constexpr,
    REST_START: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_REST: tl.constexpr,
    WORDS: tl.constexpr,
    EPS: tl.constexpr,
    HAS_MODALITY: tl.constexpr,
    HAS_REST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sorted_row = row // H_TOTAL
    head = row - sorted_row * H_TOTAL
    token = tl.load(perm_ptr + sorted_row)
    dst = head // HD
    lh = head - dst * HD
    out_row = (dst * S + token) * H_ALL + PART_OFF + lh

    m = 0
    if HAS_MODALITY:
        m = tl.where(sorted_row < SIZE0, 0, tl.where(sorted_row < SIZE0 + SIZE1, 1, 2))

    dh = tl.arange(0, BLOCK_HALF).to(tl.int64)
    hmask = dh < ROPE_HALF
    dr = tl.arange(0, BLOCK_REST).to(tl.int64)
    rmask = (REST_START + dr) < D
    base = sorted_row * ROW_STRIDE + QKV_OFF + head * D
    x1 = tl.load(qkv_ptr + base + dh, mask=hmask, other=0.0).to(tl.float32)
    x2 = tl.load(qkv_ptr + base + ROPE_HALF + dh, mask=hmask, other=0.0).to(tl.float32)
    xr = tl.load(qkv_ptr + base + REST_START + dr, mask=rmask, other=0.0).to(tl.float32)
    ss = tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0) + tl.sum(xr * xr, axis=0)
    rr = tl.rsqrt(ss / D + EPS)
    y1 = x1 * rr * tl.load(w_ptr + m * D + dh, mask=hmask, other=0.0)
    y2 = x2 * rr * tl.load(w_ptr + m * D + ROPE_HALF + dh, mask=hmask, other=0.0)
    sin = tl.load(rope_ptr + token * (2 * ROPE_HALF) + dh, mask=hmask, other=0.0)
    cos = tl.load(rope_ptr + token * (2 * ROPE_HALF) + ROPE_HALF + dh, mask=hmask, other=0.0)
    o1 = (y1 * cos - y2 * sin).to(tl.bfloat16).to(tl.float32)
    o2 = (y2 * cos + y1 * sin).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(o1), axis=0), tl.max(tl.abs(o2), axis=0))
    if HAS_REST:
        yr = xr * rr * tl.load(w_ptr + m * D + REST_START + dr, mask=rmask, other=0.0)
        or_ = yr.to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(or_), axis=0))
    scale = tl.maximum(amax, 1e-12) / 448.0
    q1 = tl.maximum(tl.minimum(o1 / scale, 448.0), -448.0).to(tl.float8e4nv)
    q2 = tl.maximum(tl.minimum(o2 / scale, 448.0), -448.0).to(tl.float8e4nv)
    row_bytes = out_row * (WORDS * 4)
    tl.store(send_u8_ptr + row_bytes + dh, tl.cast(q1, tl.uint8, bitcast=True), mask=hmask)
    tl.store(send_u8_ptr + row_bytes + ROPE_HALF + dh, tl.cast(q2, tl.uint8, bitcast=True), mask=hmask)
    if HAS_REST:
        qr = tl.maximum(tl.minimum(or_ / scale, 448.0), -448.0).to(tl.float8e4nv)
        tl.store(send_u8_ptr + row_bytes + REST_START + dr, tl.cast(qr, tl.uint8, bitcast=True), mask=rmask)
    tl.store(send_i32_ptr + out_row * WORDS + (WORDS - 1), tl.cast(scale, tl.int32, bitcast=True))


@triton.jit
def _attn_v_pack_s2h_kernel(
    qkv_ptr,
    perm_ptr,
    send_u8_ptr,
    send_i32_ptr,
    S,
    H_TOTAL: tl.constexpr,
    HD: tl.constexpr,
    H_ALL: tl.constexpr,
    PART_OFF: tl.constexpr,
    QKV_OFF: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WORDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sorted_row = row // H_TOTAL
    head = row - sorted_row * H_TOTAL
    token = tl.load(perm_ptr + sorted_row)
    dst = head // HD
    lh = head - dst * HD
    out_row = (dst * S + token) * H_ALL + PART_OFF + lh
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x = tl.load(qkv_ptr + sorted_row * ROW_STRIDE + QKV_OFF + head * D + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.maximum(tl.minimum(x / scale, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(send_u8_ptr + out_row * (WORDS * 4) + offs, tl.cast(q, tl.uint8, bitcast=True), mask=mask)
    tl.store(send_i32_ptr + out_row * WORDS + (WORDS - 1), tl.cast(scale, tl.int32, bitcast=True))


@triton.jit
def _a2a_unpack_s2h_kernel(
    recv_u8_ptr,
    recv_i32_ptr,
    out_ptr,
    D: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    q_u8 = tl.load(recv_u8_ptr + row * (WORDS * 4) + offs, mask=mask, other=0)
    scale_i32 = tl.load(recv_i32_ptr + row * WORDS + (WORDS - 1))
    scale = tl.cast(scale_i32, tl.float32, bitcast=True)
    q = tl.cast(q_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
    tl.store(out_ptr + row * D + offs, (q * scale).to(tl.bfloat16), mask=mask)


@triton.jit
def _a2a_unpack_combined_kernel(
    recv_u8_ptr,
    recv_i32_ptr,
    out_ptr,
    S,
    H_ALL: tl.constexpr,
    HEAD_OFF: tl.constexpr,
    H_LOCAL: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WORDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src = row // (S * H_LOCAL)
    rem = row - src * S * H_LOCAL
    token = rem // H_LOCAL
    lh = rem - token * H_LOCAL
    in_row = (src * S + token) * H_ALL + HEAD_OFF + lh
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    q_u8 = tl.load(recv_u8_ptr + in_row * (WORDS * 4) + offs, mask=mask, other=0)
    scale_i32 = tl.load(recv_i32_ptr + in_row * WORDS + (WORDS - 1))
    scale = tl.cast(scale_i32, tl.float32, bitcast=True)
    q = tl.cast(q_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
    tl.store(out_ptr + row * D + offs, (q * scale).to(tl.bfloat16), mask=mask)


@triton.jit
def _a2a_pack_rows_kernel(
    x_ptr,
    send_u8_ptr,
    send_i32_ptr,
    D: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.maximum(tl.minimum(x / scale, 448.0), -448.0).to(tl.float8e4nv)
    q_u8 = tl.cast(q, tl.uint8, bitcast=True)
    tl.store(send_u8_ptr + row * (WORDS * 4) + offs, q_u8, mask=mask)
    scale_i32 = tl.cast(scale, tl.int32, bitcast=True)
    tl.store(send_i32_ptr + row * WORDS + (WORDS - 1), scale_i32)


@triton.jit
def _a2a_pack_attn_rows_kernel(
    x_ptr,
    w_ptr,
    send_u8_ptr,
    send_i32_ptr,
    VALID,
    H: tl.constexpr,
    D: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    global_token = row // H
    head = row - global_token * H
    valid = global_token < VALID
    safe_token = tl.where(valid, global_token, 0)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x = tl.load(x_ptr + (head * VALID + safe_token) * D + offs, mask=valid & mask, other=0.0).to(tl.float32)
    weight = tl.load(w_ptr + row, mask=valid, other=0.0)
    x = (x * weight).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.maximum(tl.minimum(x / scale, 448.0), -448.0).to(tl.float8e4nv)
    q_u8 = tl.cast(q, tl.uint8, bitcast=True)
    tl.store(send_u8_ptr + row * (WORDS * 4) + offs, q_u8, mask=mask)
    scale = tl.where(valid, scale, 0.0)
    tl.store(send_i32_ptr + row * WORDS + (WORDS - 1), tl.cast(scale, tl.int32, bitcast=True))


@triton.jit
def _a2a_unpack_h2s_kernel(
    recv_u8_ptr,
    recv_i32_ptr,
    out_ptr,
    S,
    WS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src = row // (S * H)
    rem = row - src * S * H
    token = rem // H
    lh = rem - token * H
    out_row = token * (WS * H) + src * H + lh
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    q_u8 = tl.load(recv_u8_ptr + row * (WORDS * 4) + offs, mask=mask, other=0)
    scale_i32 = tl.load(recv_i32_ptr + row * WORDS + (WORDS - 1))
    scale = tl.cast(scale_i32, tl.float32, bitcast=True)
    q = tl.cast(q_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
    tl.store(out_ptr + out_row * D + offs, (q * scale).to(tl.bfloat16), mask=mask)


@triton.jit
def _a2a_unpack_h2s_gated_kernel(
    recv_u8_ptr,
    recv_i32_ptr,
    inv_perm_ptr,
    gate_ptr,
    out_ptr,
    S,
    H_LOCAL: tl.constexpr,
    H_TOTAL: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WORDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src = row // (S * H_LOCAL)
    rem = row - src * S * H_LOCAL
    token = rem // H_LOCAL
    lh = rem - token * H_LOCAL
    sorted_row = tl.load(inv_perm_ptr + token)
    ghead = src * H_LOCAL + lh
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    q_u8 = tl.load(recv_u8_ptr + row * (WORDS * 4) + offs, mask=mask, other=0)
    scale_i32 = tl.load(recv_i32_ptr + row * WORDS + (WORDS - 1))
    scale = tl.cast(scale_i32, tl.float32, bitcast=True)
    q = tl.cast(q_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
    val = (q * scale).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(gate_ptr + sorted_row * H_TOTAL + ghead)
    out_row = sorted_row * (H_TOTAL * D) + ghead * D
    tl.store(out_ptr + out_row + offs, (val * gate).to(tl.bfloat16), mask=mask)


@triton.jit
def _moe_pack_s2h_kernel(
    x_ptr,
    probs_ptr,
    ids_ptr,
    send_u8_ptr,
    send_i32_ptr,
    S,
    H: tl.constexpr,
    WS: tl.constexpr,
    HD: tl.constexpr,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    WORDS: tl.constexpr,
    PROBS_WORD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row // H
    head = row - token * H
    dst = head // HD
    lh = head - dst * HD
    out_row = (dst * S + token) * HD + lh
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) / 448.0
    q = tl.maximum(tl.minimum(x / scale, 448.0), -448.0).to(tl.float8e4nv)
    q_u8 = tl.cast(q, tl.uint8, bitcast=True)
    row_bytes = out_row * (WORDS * 4)
    tl.store(send_u8_ptr + row_bytes + offs, q_u8, mask=mask)
    scale_i32 = tl.cast(scale, tl.int32, bitcast=True)
    tl.store(send_i32_ptr + out_row * WORDS + (D // 4), scale_i32)

    ks = tl.arange(0, BLOCK_K).to(tl.int64)
    kmask = ks < TOP_K
    route_base = (head * S + token) * TOP_K
    ids = tl.load(ids_ptr + route_base + ks, mask=kmask, other=0).to(tl.uint8)
    tl.store(send_u8_ptr + row_bytes + (D + 4) + ks, ids, mask=kmask)
    probs = tl.load(probs_ptr + route_base + ks, mask=kmask, other=0.0)
    probs_i32 = tl.cast(probs, tl.int32, bitcast=True)
    tl.store(send_i32_ptr + out_row * WORDS + PROBS_WORD + ks, probs_i32, mask=kmask)


@triton.jit
def _moe_unpack_kernel(
    recv_u8_ptr,
    recv_i32_ptr,
    xq_u8_ptr,
    xs_ptr,
    probs_out_ptr,
    ids_out_ptr,
    S,
    WS: tl.constexpr,
    HD: tl.constexpr,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    WORDS: tl.constexpr,
    PROBS_WORD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    L = WS * S
    src = row // (S * HD)
    rem = row - src * (S * HD)
    token = rem // HD
    lh = rem - token * HD
    global_token = src * S + token
    row_bytes = row * (WORDS * 4)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    q_u8 = tl.load(recv_u8_ptr + row_bytes + offs, mask=mask, other=0)
    tl.store(xq_u8_ptr + row * D + offs, q_u8, mask=mask)
    scale_i32 = tl.load(recv_i32_ptr + row * WORDS + (D // 4))
    scale = tl.cast(scale_i32, tl.float32, bitcast=True)
    tl.store(xs_ptr + row, scale)

    ks = tl.arange(0, BLOCK_K).to(tl.int64)
    kmask = ks < TOP_K
    ids = tl.load(recv_u8_ptr + row_bytes + (D + 4) + ks, mask=kmask, other=0).to(tl.int32)
    route_out = (lh * L + global_token) * TOP_K
    tl.store(ids_out_ptr + route_out + ks, ids, mask=kmask)
    probs_i32 = tl.load(recv_i32_ptr + row * WORDS + PROBS_WORD + ks, mask=kmask, other=0)
    probs = tl.cast(probs_i32, tl.float32, bitcast=True)
    tl.store(probs_out_ptr + route_out + ks, probs, mask=kmask)


# ---------------------------------------------------------------------------
# Quantization / GEMM helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_fp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row E4M3 quantization of a 2D tensor: returns (q [M, K], scales [M])."""
    x2 = x.reshape(-1, x.shape[-1])
    M, K = x2.shape
    if M == 0:
        return (
            torch.empty((0, K), dtype=_FP8_DTYPE, device=x.device),
            torch.empty((0,), dtype=torch.float32, device=x.device),
        )
    x2 = x2.contiguous()
    q = torch.empty((M, K), dtype=_FP8_DTYPE, device=x.device)
    s = torch.empty((M,), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(K)
    warps = 8 if block >= 2048 else 4
    _quant_rows_kernel[(M,)](x2, q, s, K=K, BLOCK_K=block, num_warps=warps)
    return q, s


@torch.no_grad()
def quantize_fp8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row E4M3 quantization of [..., N, K] weights; scales have shape [..., N]."""
    shape = w.shape
    q, s = quantize_fp8_rows(w.reshape(-1, shape[-1]))
    return q.view(*shape[:-1], shape[-1]), s.view(*shape[:-1])


@torch.no_grad()
def swiglu7_quantize(
    gu: torch.Tensor, f: int, *, limit_ptr: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``swiglu7_pair`` + BF16 round + per-row FP8 quantization."""
    M = gu.shape[0]
    q = torch.empty((M, f), dtype=_FP8_DTYPE, device=gu.device)
    s = torch.empty((M,), dtype=torch.float32, device=gu.device)
    if M:
        block = triton.next_power_of_2(f)
        if block <= 2048:
            warps = 2 if M >= 32768 else 8
        elif block >= 8192 and M >= 1024:
            warps = 32 if block >= 16384 else 16
        else:
            warps = 8
        _swiglu7_quant_kernel[(M,)](
            gu,
            q,
            s,
            limit_ptr if limit_ptr is not None else s,
            F=f,
            BLOCK_F=block,
            HAS_LIMIT=limit_ptr is not None,
            num_warps=warps,
        )
    return q, s


def _scaled_mm_preq(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
) -> torch.Tensor:
    """[M, K] FP8 (row scale) @ [N, K]^T FP8 (channel scale) -> BF16 via SM90 wgmma.e4m3."""
    M, K = xq.shape
    N = wq.shape[0]
    if M == 0:
        return torch.empty((0, N), dtype=torch.bfloat16, device=xq.device)
    if K % 16 == 0 and N % 16 == 0 and xq.is_contiguous() and wq.is_contiguous():
        return torch._scaled_mm(
            xq,
            wq.t(),
            scale_a=xs.view(M, 1),
            scale_b=ws.view(1, N),
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
    xf = xq.float() * xs.view(M, 1)
    wf = wq.float() * ws.view(N, 1)
    return F.linear(xf, wf).to(torch.bfloat16)


def _grouped_fp8_mm(
    aq: torch.Tensor,
    ascale: torch.Tensor,
    wq: torch.Tensor,
    wscale: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Grouped [M, K] @ [E, N, K]^T FP8 -> BF16 with cumulative-padded ``offs``."""
    M = aq.shape[0]
    if M == 0:
        return torch.empty((0, wq.shape[1]), dtype=torch.bfloat16, device=aq.device)
    # B_t is a zero-copy column-major view [E, K, N] of contiguous [E, N, K] weights.
    return torch._scaled_grouped_mm(
        aq,
        wq.transpose(-2, -1),
        ascale,
        wscale,
        offs,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )


def _cudnn_attention_raw(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, valid: int
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    if not _HAS_CUDNN_ATTN or q.device.type != "cuda" or q.dtype != torch.bfloat16:
        return None
    if valid <= 0 or valid > q.shape[0]:
        return None
    S, H, D = q.shape
    qh = q[:valid].transpose(0, 1).unsqueeze(0)
    kh = k[:valid].transpose(0, 1).unsqueeze(0)
    vh = v[:valid].transpose(0, 1).unsqueeze(0)
    out, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
        qh, kh, vh, None, True, 0.0, False, False, scale=D**-0.5
    )
    out_h = out[0]
    if not out_h.is_contiguous():
        out_h = out_h.contiguous()
    lse0 = lse[0]
    if not lse0.is_contiguous():
        lse0 = lse0.contiguous()
    return out_h, lse0


def _attention_with_sinks_fast(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int
) -> torch.Tensor:
    """Hopper cuDNN FlashAttention with the same log-sum-exp sink rescaling as the BF16 reference."""
    if valid == 0:
        return q.new_zeros(q.shape)
    raw = _cudnn_attention_raw(q, k, v, valid)
    if raw is None:
        return attention_with_sinks(q, k, v, sinks, valid)
    return _attention_from_raw(raw[0], raw[1], q.shape, q.dtype, sinks, valid)


def _attention_from_raw(
    raw_out: torch.Tensor,
    lse0: torch.Tensor,
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    sinks: torch.Tensor,
    valid: int,
) -> torch.Tensor:
    S, H, D = shape
    weight = torch.sigmoid(lse0.T - sinks.float())[..., None]
    out = (raw_out.transpose(0, 1).float() * weight).to(dtype)
    if valid < S:
        out = torch.cat([out, out.new_zeros(S - valid, H, D, dtype=dtype)], dim=0)
    return out


def _gather_rows_u8(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Row gather for 1-byte (FP8/UINT8) tensors using 64-bit copies when the row is 8-byte aligned."""
    if x.dtype == torch.float8_e4m3fn or x.dtype == torch.uint8:
        d = x.shape[-1]
        if d % 8 == 0 and x.is_contiguous():
            x64 = x.view(torch.int64).view(x.shape[0], d // 8)
            return x64.index_select(0, index).view(x.dtype).view(-1, d)
    return x.index_select(0, index)


def _rms_norm_bf16_fast(x: torch.Tensor, norm, sizes: list[int]) -> torch.Tensor:
    """Fused BF16 modality-aware RMSNorm for the block pre-norms."""
    k = x.shape[-1]
    nmod = norm.num_modality
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or norm.weight.dtype != torch.float32
        or not norm.weight.is_contiguous()
        or norm.out_dtype not in (None, torch.bfloat16)
        or k == 0
        or nmod not in (1, NUM_MODALITY)
        or (nmod == NUM_MODALITY and (len(sizes) != NUM_MODALITY or sum(sizes) != x.shape[0]))
    ):
        return norm(x, sizes)
    x2 = x.contiguous().view(-1, k)
    out = torch.empty_like(x2)
    size0, size1 = (sizes[0], sizes[1]) if nmod == NUM_MODALITY else (0, 0)
    _rmsnorm_modality_bf16_kernel[(x2.shape[0],)](
        x2,
        norm.weight,
        out,
        size0,
        size1,
        K=k,
        BLOCK_K=2048,
        EPS=norm.eps,
        HAS_MODALITY=nmod == NUM_MODALITY,
        num_warps=4,
    )
    return out.view(x.shape)


def _topk_router_fast(scores: torch.Tensor, bias: torch.Tensor, top_k: int) -> torch.Tensor:
    """Fused bias-add + top-k over the last dim without materializing the biased score tensor."""
    h, s, e = scores.shape
    if (
        not scores.is_cuda
        or scores.dtype != torch.float32
        or bias.dtype != torch.float32
        or bias.numel() != h * e
        or top_k > e
        or e > 1024
    ):
        return (scores + bias.view(h, 1, e)).topk(top_k, dim=-1).indices
    scores = scores.contiguous()
    bias = bias.contiguous().view(h, e)
    ids = torch.empty((h, s, top_k), dtype=torch.int64, device=scores.device)
    _topk_router_kernel[(h * s,)](
        scores,
        bias,
        ids,
        s,
        E=e,
        BLOCK_E=triton.next_power_of_2(e),
        TOP_K=top_k,
        num_warps=1,
    )
    return ids


def _expert_counts(e: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Exact per-expert counts without the host-side synchronization of ``bincount``."""
    counts = torch.histc(e.float(), bins=num_experts, min=0, max=num_experts)
    return counts.to(torch.int32)


def _enable_fp8_a2a(layer_idx: Optional[int], kind: str) -> bool:
    if layer_idx is None:
        return True
    if kind == "attn":
        return layer_idx >= _A2A_ATTN_MIN_LAYER
    if kind == "moe_combine":
        return layer_idx >= _A2A_MOE_COMBINE_MIN_LAYER
    return True


def _fp8_seq_to_head(x: torch.Tensor) -> torch.Tensor:
    """Packed per-row E4M3 Ulysses transform ``[s, H, D] -> [ws * s, H / ws, D]``."""
    ws = parallel.world_size()
    if (
        ws <= 1
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[1] % ws
        or x.shape[-1] % 4
        or x.shape[-1] == 0
    ):
        return parallel.seq_to_head(x)
    s, h_total, d = x.shape
    h = h_total // ws
    words = d // 4 + 1
    x = x.contiguous()
    send = torch.empty((ws, s, h, words), dtype=torch.int32, device=x.device)
    recv = torch.empty_like(send)
    block = triton.next_power_of_2(d)
    warps = 8 if block >= 2048 else 4
    _a2a_pack_s2h_kernel[(s * h_total,)](
        x,
        send.view(torch.uint8),
        send,
        s,
        H=h_total,
        WS=ws,
        HD=h,
        D=d,
        WORDS=words,
        BLOCK_D=block,
        num_warps=warps,
    )
    dist.all_to_all_single(recv, send)
    del send
    out = torch.empty((ws * s, h, d), dtype=torch.bfloat16, device=x.device)
    _a2a_unpack_s2h_kernel[(ws * s * h,)](
        recv.view(torch.uint8),
        recv,
        out,
        D=d,
        WORDS=words,
        BLOCK_D=block,
        num_warps=warps,
    )
    del recv
    return out


def _fp8_head_to_seq(x: torch.Tensor, s: int) -> torch.Tensor:
    """Packed per-row E4M3 inverse Ulysses transform ``[ws * s, h, D] -> [s, ws * h, D]``."""
    ws = parallel.world_size()
    if (
        ws <= 1
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[0] != ws * s
        or x.shape[-1] % 4
        or x.shape[-1] == 0
    ):
        return parallel.head_to_seq(x)
    h, d = x.shape[1], x.shape[2]
    words = d // 4 + 1
    x = x.contiguous()
    send = torch.empty((ws, s, h, words), dtype=torch.int32, device=x.device)
    nrows = ws * s * h
    block = triton.next_power_of_2(d)
    warps = 8 if block >= 2048 else 4
    _a2a_pack_rows_kernel[(nrows,)](
        x,
        send.view(torch.uint8),
        send,
        D=d,
        WORDS=words,
        BLOCK_D=block,
        num_warps=warps,
    )
    return _fp8_head_to_seq_packed(send, s, h, d)


def _fp8_head_to_seq_packed(send: torch.Tensor, s: int, h: int, d: int) -> torch.Tensor:
    ws = parallel.world_size()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    del send
    out = torch.empty((s, ws * h, d), dtype=torch.bfloat16, device=recv.device)
    nrows = ws * s * h
    words = d // 4 + 1
    block = triton.next_power_of_2(d)
    warps = 8 if block >= 2048 else 4
    _a2a_unpack_h2s_kernel[(nrows,)](
        recv.view(torch.uint8),
        recv,
        out,
        s,
        WS=ws,
        H=h,
        D=d,
        WORDS=words,
        BLOCK_D=block,
        num_warps=warps,
    )
    del recv
    return out


# ---------------------------------------------------------------------------
# Double-buffered dense weight all-gather pipeline
# ---------------------------------------------------------------------------


class _ScratchPool:
    def __init__(self, device: torch.device, nbytes: int) -> None:
        self.device = device
        self.nbytes = nbytes
        self.bufs = [torch.empty(nbytes, dtype=torch.uint8, device=device) for _ in range(2)]
        self.comm_stream = torch.cuda.Stream(device=device)
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.free = [torch.cuda.Event() for _ in range(2)]
        self.trigger = [torch.cuda.Event() for _ in range(2)]


_SCRATCH_POOLS: dict[torch.device, _ScratchPool] = {}


def _ensure_pool(device: torch.device, nbytes: int) -> _ScratchPool:
    pool = _SCRATCH_POOLS.get(device)
    if pool is None or pool.nbytes < nbytes:
        _SCRATCH_POOLS.pop(device, None)
        pool = None
        pool = _ScratchPool(device, nbytes)
        _SCRATCH_POOLS[device] = pool
    return pool


class FP8LayerState(nn.Module):
    """Layer-wide ZeRO shard of dense weights (FP8/BF16/FP32) plus the active full-weight view."""

    def __init__(self, full_bytes: int, chunk_bytes: int, ws: int, resident: bool = False) -> None:
        super().__init__()
        self.full_bytes = full_bytes
        self.chunk_bytes = chunk_bytes
        self.ws = ws
        self.resident = resident
        self._active_full: Optional[torch.Tensor] = None
        self.register_buffer("shard_qw", torch.empty(0, dtype=torch.uint8), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.shard_qw.device

    @contextmanager
    def layer_context(self):
        """Use pipeline-provided weights or synchronously gather this layer for standalone/Tier-1 calls."""
        if self._active_full is not None:
            yield
            return
        if self.resident:
            self._active_full = self.shard_qw[: self.full_bytes]
            try:
                yield
            finally:
                self._active_full = None
            return
        pool = _ensure_pool(self.device, self.full_bytes)
        dst = pool.bufs[0][: self.full_bytes]
        if self.ws > 1 and dist.is_initialized():
            current = torch.cuda.current_stream(self.device)
            current.wait_stream(pool.comm_stream)
            dist.all_gather_into_tensor(dst, self.shard_qw)
        else:
            dst.copy_(self.shard_qw[: self.full_bytes])
        self._active_full = dst
        try:
            yield
        finally:
            self._active_full = None


def _launch_prefetch(pool: _ScratchPool, state: FP8LayerState, slot: int, wait_free: bool) -> None:
    if state.ws == 1 or not dist.is_initialized():
        with torch.cuda.stream(pool.comm_stream):
            pool.bufs[slot][: state.full_bytes].copy_(state.shard_qw)
            pool.ready[slot].record(pool.comm_stream)
        return
    if wait_free:
        pool.comm_stream.wait_event(pool.free[slot])
    dst = pool.bufs[slot][: state.full_bytes]
    with torch.cuda.stream(pool.comm_stream):
        work = dist.all_gather_into_tensor(dst, state.shard_qw, async_op=True)
        work.wait()
        pool.ready[slot].record(pool.comm_stream)


def _launch_prefetch_after(pool: _ScratchPool, state: FP8LayerState, slot: int, current: torch.cuda.Stream) -> None:
    """Start a prefetch after compute has reached the safe post-attention point in the current layer."""
    pool.trigger[slot].record(current)
    pool.comm_stream.wait_event(pool.trigger[slot])
    if state.ws == 1 or not dist.is_initialized():
        with torch.cuda.stream(pool.comm_stream):
            pool.bufs[slot][: state.full_bytes].copy_(state.shard_qw)
            pool.ready[slot].record(pool.comm_stream)
        return
    dst = pool.bufs[slot][: state.full_bytes]
    with torch.cuda.stream(pool.comm_stream):
        work = dist.all_gather_into_tensor(dst, state.shard_qw, async_op=True)
        work.wait()
        pool.ready[slot].record(pool.comm_stream)


@torch.no_grad()
def run_fp8_layers(layers, hidden: torch.Tensor, rope: torch.Tensor, ctx) -> torch.Tensor:
    """Run all transformer layers with layer-level double-buffered async dense-weight prefetch."""
    states = [getattr(layer, "_fp8_state", None) for layer in layers]
    if not states or any(state is None for state in states):
        for layer in layers:
            hidden = layer(hidden, rope, ctx)
        return hidden

    max_bytes = max((state.full_bytes for state in states if not state.resident), default=0)
    pool = _ensure_pool(states[0].device, max_bytes) if max_bytes else None
    current = torch.cuda.current_stream(states[0].device)
    # Shards are static after quantization; order the comm stream after any pending setup on the compute stream.
    if pool is not None:
        pool.comm_stream.wait_stream(current)

    n = len(layers)
    if pool is not None:
        for i in range(min(2, n)):
            if not states[i].resident:
                _launch_prefetch(pool, states[i], i & 1, wait_free=False)

    pending = None
    for i, layer in enumerate(layers):
        slot = i & 1
        state = states[i]
        if pending is not None:
            target_state, target_slot = pending

            def _prefetch(target_state=target_state, target_slot=target_slot):
                _launch_prefetch_after(pool, target_state, target_slot, current)

            ctx._fp8_after_attn_a2a = _prefetch
            pending = None
        if state.resident:
            state._active_full = state.shard_qw[: state.full_bytes]
        else:
            current.wait_event(pool.ready[slot])
            state._active_full = pool.bufs[slot][: state.full_bytes]
        try:
            hidden = layer(hidden, rope, ctx)
        finally:
            state._active_full = None
        callback = getattr(ctx, "_fp8_after_attn_a2a", None)
        if callback is not None:
            ctx._fp8_after_attn_a2a = None
            callback()
        if i + 2 < n and not states[i + 2].resident:
            pool.free[slot].record(current)
            if i + 1 <= 3:
                _launch_prefetch(pool, states[i + 2], slot, wait_free=True)
            else:
                pending = (states[i + 2], slot)
    if getattr(ctx, "_fp8_after_attn_a2a", None) is not None:
        ctx._fp8_after_attn_a2a = None
    return hidden


# ---------------------------------------------------------------------------
# Dense ZeRO-sharded GroupedLinear
# ---------------------------------------------------------------------------


class FP8ShardedGroupedLinear(nn.Module):
    """Dense GroupedLinear whose layer-wide shard is fetched asynchronously once per layer."""

    def __init__(self, orig: GroupedLinear, quant: str = "fp8") -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.num_modality = orig.num_modality
        self.total_rows = orig.weight.shape[0]
        self.quant = quant
        if self.total_rows != self.num_modality * self.out_features:
            raise ValueError("unexpected GroupedLinear weight shape")
        if quant == "fp8":
            self.storage_dtype = _FP8_DTYPE
            self.itemsize = 1
            q, s = quantize_fp8_rows(orig.weight.data)
            self.register_buffer("scales", s.view(self.total_rows, 1).contiguous(), persistent=False)
            self._pending = q
        elif quant == "bf16":
            self.storage_dtype = torch.bfloat16
            self.itemsize = 2
            self.register_buffer("scales", torch.empty(0, dtype=torch.float32), persistent=False)
            self._pending = orig.weight.data
        elif quant == "fp32":
            self.storage_dtype = torch.float32
            self.itemsize = 4
            self.register_buffer("scales", torch.empty(0, dtype=torch.float32), persistent=False)
            self._pending = orig.weight.data
        else:
            raise ValueError(f"unsupported dense weight kind: {quant}")
        self.nbytes = self.total_rows * self.in_features * self.itemsize
        self.offset = 0
        self.layer_state: Optional[FP8LayerState] = None

    @property
    def is_fp8(self) -> bool:
        return self.quant == "fp8"

    def _full_weight(self) -> torch.Tensor:
        state = self.layer_state
        if state is None or state._active_full is None:
            raise RuntimeError("FP8ShardedGroupedLinear used outside its FP8LayerState context")
        raw = state._active_full[self.offset : self.offset + self.nbytes]
        return raw.view(self.storage_dtype).view(self.total_rows, self.in_features)

    def forward(
        self,
        x: Optional[torch.Tensor] = None,
        sizes: Optional[list[int]] = None,
        *,
        xq: Optional[torch.Tensor] = None,
        xs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.quant != "fp8":
            if x is None:
                raise ValueError("BF16/FP32 dense linear requires x")
            w = self._full_weight()
            if self.num_modality == 1:
                return F.linear(x, w)
            if sizes is None:
                raise ValueError("num_modality > 1 requires per-modality sizes")
            w_m = w.view(self.num_modality, self.out_features, self.in_features)
            out = x.new_empty(x.shape[0], self.out_features)
            for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
                if rows.shape[0]:
                    torch.mm(rows, w_m[i].t(), out=out_rows)
            return out

        if xq is None:
            if x is None:
                raise ValueError("FP8ShardedGroupedLinear needs x or (xq, xs)")
            xq, xs = quantize_fp8_rows(x)
        if xs is None:
            raise ValueError("missing activation scales")
        M = xq.shape[0]
        qw = self._full_weight()
        if self.num_modality == 1:
            return _scaled_mm_preq(xq, xs, qw, self.scales.view(-1))

        if sizes is None:
            raise ValueError("num_modality > 1 requires per-modality sizes")
        qw_m = qw.view(self.num_modality, self.out_features, self.in_features)
        sc_m = self.scales.view(self.num_modality, self.out_features)
        out = torch.empty((M, self.out_features), dtype=torch.bfloat16, device=xq.device)
        start = 0
        for m, n in enumerate(sizes):
            end = start + n
            if end > start:
                out[start:end] = _scaled_mm_preq(xq[start:end], xs[start:end], qw_m[m], sc_m[m])
            start = end
        return out


# ---------------------------------------------------------------------------
# Fused manifold-constrained hyper-connections (mHC)
# ---------------------------------------------------------------------------


class FastHyperConnection(nn.Module):
    """Fused RMSNorm/projection/Sinkhorn/mix mHC with the same numerics as :class:`HyperConnection`."""

    EPS = 1e-12
    SINKHORN_ITERS = 20

    def __init__(self, orig: HyperConnection) -> None:
        super().__init__()
        self.n = orig.n
        self.proj = orig.proj
        self.bias = orig.bias
        self.num_modality = orig.proj.num_modality
        self.out_features = orig.proj.out_features

    def _proj_weight(self) -> torch.Tensor:
        if isinstance(self.proj, FP8ShardedGroupedLinear):
            return self.proj._full_weight()
        return self.proj.weight

    def _pre_fallback(self, s: torch.Tensor, ctx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, n = s.shape[0], self.n
        x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = torch.softmax(res.view(T, n, n), dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + self.EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + self.EPS)
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    def pre(self, s: torch.Tensor, ctx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, n, C = s.shape
        if n != 4 or self.out_features != 24 or s.dtype != torch.bfloat16:
            return self._pre_fallback(s, ctx)
        if T == 0:
            device = s.device
            return (
                torch.empty((0, 4), dtype=torch.bfloat16, device=device),
                torch.empty((0, 16), dtype=torch.bfloat16, device=device),
                torch.empty((0, C), dtype=torch.bfloat16, device=device),
            )

        K = n * C
        xnorm = torch.empty((T, K), dtype=torch.float32, device=s.device)
        full_block = triton.next_power_of_2(K)
        if K <= 32768 and full_block <= 32768 and s.is_contiguous():
            if self.num_modality == 1:
                _mhc_rms_full_kernel[(T,)](s, xnorm, K=K, BLOCK_K=full_block, num_warps=8)
            else:
                start = 0
                for sz in ctx.sizes:
                    end = start + sz
                    if sz:
                        _mhc_rms_full_kernel[(sz,)](
                            s[start:end],
                            xnorm[start:end],
                            K=K,
                            BLOCK_K=full_block,
                            num_warps=8,
                        )
                    start = end
                if start != T:
                    return self._pre_fallback(s, ctx)
        else:
            BLOCK_M = 4
            if self.num_modality == 1:
                _mhc_rms_kernel[(triton.cdiv(T, BLOCK_M),)](
                    s, xnorm, T, K=K, BLOCK_M=BLOCK_M, BLOCK_K=2048, num_warps=8
                )
            else:
                start = 0
                for sz in ctx.sizes:
                    end = start + sz
                    if sz:
                        _mhc_rms_kernel[(triton.cdiv(sz, BLOCK_M),)](
                            s[start:end],
                            xnorm[start:end],
                            sz,
                            K=K,
                            BLOCK_M=BLOCK_M,
                            BLOCK_K=2048,
                            num_warps=8,
                        )
                    start = end
                if start != T:
                    return self._pre_fallback(s, ctx)

        w = self._proj_weight()
        if self.num_modality == 1:
            h = torch.mm(xnorm, w.t())
        else:
            w_m = w.view(self.num_modality, 24, K)
            h = torch.empty((T, 24), dtype=torch.float32, device=s.device)
            start = 0
            for m, sz in enumerate(ctx.sizes):
                end = start + sz
                if sz:
                    torch.mm(xnorm[start:end], w_m[m].t(), out=h[start:end])
                start = end
        del xnorm

        h_post = torch.empty((T, 4), dtype=torch.bfloat16, device=s.device)
        h_res = torch.empty((T, 16), dtype=torch.bfloat16, device=s.device)
        mixed = torch.empty((T, C), dtype=torch.bfloat16, device=s.device)
        _mhc_act_mix_kernel[(triton.cdiv(T, 16),)](
            h,
            self.bias,
            s,
            h_post,
            h_res,
            mixed,
            T,
            C=C,
            EPS=self.EPS,
            BLOCK_T=16,
            BLOCK_C=1024,
            num_warps=8,
        )
        return h_post, h_res, mixed

    def post(
        self, s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
    ) -> torch.Tensor:
        T, n, C = s.shape
        if n != 4 or s.dtype != torch.bfloat16 or h_res.shape[-1] != 16:
            spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
            return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)
        dst = torch.empty_like(s)
        if T:
            _mhc_post_kernel[(T, triton.cdiv(C, 2048))](
                s, out, h_post, h_res, dst, C=C, BLOCK_C=2048, num_warps=8
            )
        return dst

    def post_parts(
        self,
        s: torch.Tensor,
        parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        T, n, C = s.shape
        o0, o1, o2 = parts
        if (
            n != 4
            or s.dtype != torch.bfloat16
            or not s.is_contiguous()
            or h_res.shape[-1] != 16
            or o0.shape != (T, C)
            or o1.shape != (T, C)
            or o2.shape != (T, C)
            or not (o0.is_contiguous() and o1.is_contiguous() and o2.is_contiguous())
        ):
            return self.post(s, o0 + (o1 + o2), h_post, h_res)
        dst = torch.empty_like(s)
        if T:
            _mhc_post3_kernel[(T, triton.cdiv(C, 2048))](
                s, o0, o1, o2, h_post, h_res, dst, C=C, BLOCK_C=2048, num_warps=8
            )
        return dst


# ---------------------------------------------------------------------------
# Routed MoE (EP=8, grouped SM90 FP8 GEMM)
# ---------------------------------------------------------------------------


class FP8MultiHeadMoE(nn.Module):
    """Expert-parallel routed MoE using one grouped FP8 GEMM per gate/up and down projection."""

    def __init__(self, orig: MultiHeadMoE, layer_idx: Optional[int] = None) -> None:
        super().__init__()
        self.num_heads = orig.num_heads
        self.num_experts = orig.num_experts
        self.top_k = orig.top_k
        self.route_scale = orig.route_scale
        self.d_head = orig.d_head
        self.d_expert = orig.d_expert
        self.padded_heads = orig.padded_heads
        self.local_heads = orig.local_heads
        self.head_start = orig.head_start
        self.layer_idx = layer_idx
        self._use_fp8_dispatch = True
        self._use_fp8_combine = _enable_fp8_a2a(layer_idx, "moe_combine")

        # The full router is ZeRO-sharded with the rest of the layer: the same resident bytes as the old local
        # head slice, but every rank can route its local tokens for all heads before the EP dispatch.
        router_source = nn.Module()
        router_source.in_features = orig.d_head
        router_source.out_features = orig.padded_heads * orig.num_experts
        router_source.num_modality = 1
        router_source.weight = orig.router.weight.data
        self.router = FP8ShardedGroupedLinear(router_source, quant="fp32")
        self.register_buffer("expert_bias", orig.router.expert_bias.data.clone())

        q_gu, s_gu = quantize_fp8_per_row(orig.W_gate_up.data)
        q_dn, s_dn = quantize_fp8_per_row(orig.W_down.data)
        self.register_buffer("W_gate_up_q", q_gu.contiguous())
        self.register_buffer("W_gate_up_s", s_gu.contiguous())
        self.register_buffer("W_down_q", q_dn.contiguous())
        self.register_buffer("W_down_s", s_dn.contiguous())

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [L, lH, d] -> probs, ids each [lH, L, top_k], matching the FP32 reference router exactly."""
        lH, E = self.local_heads, self.num_experts
        lo, hi = self.head_start, self.head_start + lH
        gate = self.router._full_weight().view(self.padded_heads, E, self.d_head)[lo:hi]
        router_x = x.transpose(0, 1).to(torch.float32, memory_format=torch.contiguous_format)
        scores = torch.sigmoid(torch.bmm(router_x, gate.transpose(1, 2)))
        biased = scores + self.expert_bias.view(self.padded_heads, 1, E)[lo:hi]
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _route_local(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route local tokens for every head before EP dispatch: x [S, padded_heads, d] -> [H, S, k]."""
        H, E = self.padded_heads, self.num_experts
        gate = self.router._full_weight().view(H, E, self.d_head)
        router_x = x.transpose(0, 1).to(torch.float32, memory_format=torch.contiguous_format)
        scores = torch.sigmoid(torch.bmm(router_x, gate.transpose(1, 2)))
        ids = _topk_router_fast(scores, self.expert_bias, int(self.top_k))
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    @torch.no_grad()
    def _dispatch_compressed(
        self,
        x: torch.Tensor,
        probs_local: torch.Tensor,
        ids_local: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """EP dispatch: packed per-row FP8 features plus FP32 routing metadata in one all-to-all."""
        ws = parallel.world_size()
        s, h_total, d = x.shape
        h = self.local_heads
        top_k = int(self.top_k)
        k_pad = (top_k + 3) // 4 * 4
        words = (d + 4 + k_pad + 4 * top_k) // 4
        probs_word = d // 4 + 1 + k_pad // 4
        x = x.contiguous()
        probs_local = probs_local.contiguous()
        ids_local = ids_local.contiguous()
        send = torch.empty((ws, s, h, words), dtype=torch.int32, device=x.device)
        recv = torch.empty_like(send)
        block_d = triton.next_power_of_2(d)
        block_k = triton.next_power_of_2(top_k)
        warps = 8 if block_d >= 2048 else 4
        _moe_pack_s2h_kernel[(s * h_total,)](
            x,
            probs_local,
            ids_local,
            send.view(torch.uint8),
            send,
            s,
            H=h_total,
            WS=ws,
            HD=h,
            D=d,
            TOP_K=top_k,
            WORDS=words,
            PROBS_WORD=probs_word,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
            num_warps=warps,
        )
        dist.all_to_all_single(recv, send)
        del send
        L = ws * s
        xq_ext = torch.empty((L * h + 1, d), dtype=_FP8_DTYPE, device=x.device)
        xs_ext = torch.zeros((L * h + 1,), dtype=torch.float32, device=x.device)
        probs = torch.empty((h, L, top_k), dtype=torch.float32, device=x.device)
        ids = torch.empty((h, L, top_k), dtype=torch.int32, device=x.device)
        _moe_unpack_kernel[(L * h,)](
            recv.view(torch.uint8),
            recv,
            xq_ext.view(torch.uint8),
            xs_ext,
            probs,
            ids,
            s,
            WS=ws,
            HD=h,
            D=d,
            TOP_K=top_k,
            WORDS=words,
            PROBS_WORD=probs_word,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
            num_warps=warps,
        )
        xq_ext[-1].zero_()
        return xq_ext, xs_ext, probs, ids

    @torch.no_grad()
    def _experts(
        self,
        x: Optional[torch.Tensor] = None,
        probs: Optional[torch.Tensor] = None,
        ids: Optional[torch.Tensor] = None,
        *,
        xq_ext: Optional[torch.Tensor] = None,
        xs_ext: Optional[torch.Tensor] = None,
        pack_combine: bool = False,
    ) -> torch.Tensor:
        if x is not None:
            L, lH, d = x.shape
            xq_ext = torch.empty((lH * L + 1, d), dtype=_FP8_DTYPE, device=x.device)
            xs_ext = torch.zeros((lH * L + 1,), dtype=torch.float32, device=x.device)
            xq_ext[:-1], xs_ext[:-1] = quantize_fp8_rows(x.reshape(lH * L, d))
            xq_ext[-1].zero_()
        else:
            if xq_ext is None or xs_ext is None or probs is None or ids is None:
                raise ValueError("FP8MultiHeadMoE._experts needs x or prequantized inputs and routing")
            lH, L, d = probs.shape[0], probs.shape[1], xq_ext.shape[1]
        device = xq_ext.device
        E, top_k = self.num_experts, self.top_k
        lE = lH * E
        top_k = int(top_k)

        # Flatten assignments in [head, token, k] order and route each head to its own expert block.
        head_offsets = (torch.arange(lH, device=device, dtype=torch.int32) * E).view(lH, 1, 1)
        flat_e = (ids.to(torch.int32) + head_offsets).reshape(-1).contiguous()
        flat_w = probs.reshape(-1).contiguous()
        M_assign = lH * L * top_k

        counts = _expert_counts(flat_e, lE)
        counts_pad = ((counts + (_GROUP_ALIGN - 1)) // _GROUP_ALIGN) * _GROUP_ALIGN
        offs = counts_pad.cumsum(0, dtype=torch.int32).contiguous()
        # Use a fixed upper bound so routing never synchronizes on offs[-1].item().
        M_cap = M_assign + _GROUP_ALIGN * lE
        pad_starts = (offs - counts_pad).contiguous()
        counter = pad_starts.clone()
        dest_flat = torch.empty(M_assign, dtype=torch.int32, device=device)
        src_pad = torch.full((M_cap,), lH * L, dtype=torch.int32, device=device)
        BLOCK = 1024
        _moe_route_atomic_kernel[(triton.cdiv(M_assign, BLOCK),)](
            flat_e,
            counter,
            dest_flat,
            src_pad,
            M_assign,
            L=L,
            LH=lH,
            TOP_K=top_k,
            BLOCK=BLOCK,
            num_warps=8,
        )

        # Gather the already-quantized unique [head, token] vectors in expert order.
        aq = _gather_rows_u8(xq_ext, src_pad)
        ascale = xs_ext.index_select(0, src_pad)
        del xq_ext, xs_ext

        gu = _grouped_fp8_mm(aq, ascale, self.W_gate_up_q, self.W_gate_up_s, offs)
        del aq, ascale
        hq, hs = swiglu7_quantize(gu, self.d_expert, limit_ptr=offs[lE - 1 :])
        del gu

        out_pad = _grouped_fp8_mm(hq, hs, self.W_down_q, self.W_down_s, offs)
        del hq, hs

        if pack_combine:
            ws = parallel.world_size()
            if L % ws:
                raise ValueError("packed MoE combine requires a sequence length divisible by world size")
            words = d // 4 + 1
            send = torch.empty((ws, L // ws, lH, words), dtype=torch.int32, device=device)
            _expert_reduce_pack_kernel[(L * lH,)](
                out_pad,
                dest_flat,
                flat_w,
                send.view(torch.uint8),
                send,
                L=L,
                LH=lH,
                TOP_K=top_k,
                D=d,
                WORDS=words,
                BLOCK_D=triton.next_power_of_2(d),
                num_warps=4,
            )
            return send

        out = torch.empty((L, lH, d), dtype=torch.bfloat16, device=device)
        _expert_reduce_kernel[(L * lH,)](
            out_pad,
            dest_flat,
            flat_w,
            out,
            L=L,
            LH=lH,
            TOP_K=top_k,
            D=d,
            BLOCK_D=triton.next_power_of_2(d),
            num_warps=4,
        )
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = torch.cat(
                [heads, heads.new_zeros(s, self.padded_heads - self.num_heads, self.d_head)], dim=1
            )
        ws = parallel.world_size()
        use_dispatch = (
            self._use_fp8_dispatch
            and ws > 1
            and heads.is_cuda
            and self.num_experts <= 256
            and self.d_head % 4 == 0
            and self.padded_heads % ws == 0
        )
        if use_dispatch:
            probs_local, ids_local = self._route_local(heads)
            xq_ext, xs_ext, probs, ids = self._dispatch_compressed(heads, probs_local, ids_local)
            del probs_local, ids_local, heads
            if self._use_fp8_combine:
                send = self._experts(None, probs, ids, xq_ext=xq_ext, xs_ext=xs_ext, pack_combine=True)
                out = _fp8_head_to_seq_packed(send, s, self.local_heads, self.d_head)
            else:
                out = self._experts(None, probs, ids, xq_ext=xq_ext, xs_ext=xs_ext)
                out = parallel.head_to_seq(out)
            del xq_ext, xs_ext, probs, ids
        else:
            heads = parallel.seq_to_head(heads)
            probs, ids = self._route(heads)
            out = self._experts(heads, probs, ids)
            out = parallel.head_to_seq(out)
        return out[:, : self.num_heads].reshape(s, -1)


# ---------------------------------------------------------------------------
# FP8 layer wrappers
# ---------------------------------------------------------------------------


class FP8Attention(nn.Module):
    def __init__(self, orig: Attention, layer_idx: Optional[int] = None) -> None:
        super().__init__()
        self.num_heads_q = orig.num_heads_q
        self.num_heads_kv = orig.num_heads_kv
        self.head_dim = orig.head_dim
        self.q_size = orig.q_size
        self.kv_size = orig.kv_size
        self.pre_norm = orig.pre_norm
        self.linear_g = orig.linear_g
        self.linear_qkv = orig.linear_qkv
        self.linear_proj = orig.linear_proj
        self.sinks = orig.sinks
        self.q_norm = orig.q_norm
        self.k_norm = orig.k_norm
        self.layer_idx = layer_idx
        self._use_fp8_a2a = _enable_fp8_a2a(layer_idx, "attn")

    @torch.no_grad()
    def _qkv_seq_to_head_fast(self, qkv: torch.Tensor, rope: torch.Tensor, ctx):
        ws = parallel.world_size()
        s, row_stride = qkv.shape
        h, g, d = self.num_heads_q, self.num_heads_kv, self.head_dim
        nmod = self.q_norm.num_modality
        rope_dim = rope.shape[1] if rope.ndim == 2 else 0
        if (
            ws <= 1
            or not qkv.is_cuda
            or qkv.dtype != torch.bfloat16
            or not qkv.is_contiguous()
            or row_stride != self.q_size + 2 * self.kv_size
            or rope.dtype != torch.float32
            or rope.ndim != 2
            or not rope.is_contiguous()
            or rope.shape[0] != s
            or rope_dim == 0
            or rope_dim > d
            or rope_dim % 2 != 0
            or ctx.perm.dtype not in (torch.int64, torch.int32)
            or not ctx.perm.is_contiguous()
            or d < 16
            or d % 4 != 0
            or h % ws != 0
            or g % ws != 0
            or self.q_norm.weight.dtype != torch.float32
            or self.k_norm.weight.dtype != torch.float32
            or not self.q_norm.weight.is_contiguous()
            or not self.k_norm.weight.is_contiguous()
            or self.k_norm.num_modality != nmod
            or nmod not in (1, NUM_MODALITY)
            or (nmod == NUM_MODALITY and (len(ctx.sizes) != NUM_MODALITY or sum(ctx.sizes) != s))
        ):
            return None

        hd_q, hd_kv = h // ws, g // ws
        h_all = hd_q + 2 * hd_kv
        words = d // 4 + 1
        block_d = triton.next_power_of_2(d)
        rope_half = rope_dim // 2
        block_half = triton.next_power_of_2(rope_half)
        block_rest = triton.next_power_of_2(max(d - rope_dim, 1))
        has_rest = d > rope_dim
        size0, size1 = (ctx.sizes[0], ctx.sizes[1]) if nmod == NUM_MODALITY else (0, 0)
        has_mod = nmod == NUM_MODALITY
        device = qkv.device
        send = torch.empty((ws, s, h_all, words), dtype=torch.int32, device=device)
        wq = self.q_norm.weight.view(-1, d)
        wk = self.k_norm.weight.view(-1, d)
        _attn_norm_rope_pack_s2h_kernel[(s * h,)](
            qkv,
            wq,
            rope,
            ctx.perm,
            send.view(torch.uint8),
            send,
            s,
            size0,
            size1,
            H_TOTAL=h,
            HD=hd_q,
            H_ALL=h_all,
            PART_OFF=0,
            QKV_OFF=0,
            ROW_STRIDE=row_stride,
            D=d,
            ROPE_HALF=rope_half,
            REST_START=rope_dim,
            BLOCK_HALF=block_half,
            BLOCK_REST=block_rest,
            WORDS=words,
            EPS=self.q_norm.eps,
            HAS_MODALITY=has_mod,
            HAS_REST=has_rest,
            num_warps=1,
        )
        _attn_norm_rope_pack_s2h_kernel[(s * g,)](
            qkv,
            wk,
            rope,
            ctx.perm,
            send.view(torch.uint8),
            send,
            s,
            size0,
            size1,
            H_TOTAL=g,
            HD=hd_kv,
            H_ALL=h_all,
            PART_OFF=hd_q,
            QKV_OFF=self.q_size,
            ROW_STRIDE=row_stride,
            D=d,
            ROPE_HALF=rope_half,
            REST_START=rope_dim,
            BLOCK_HALF=block_half,
            BLOCK_REST=block_rest,
            WORDS=words,
            EPS=self.k_norm.eps,
            HAS_MODALITY=has_mod,
            HAS_REST=has_rest,
            num_warps=1,
        )
        _attn_v_pack_s2h_kernel[(s * g,)](
            qkv,
            ctx.perm,
            send.view(torch.uint8),
            send,
            s,
            H_TOTAL=g,
            HD=hd_kv,
            H_ALL=h_all,
            PART_OFF=hd_q + hd_kv,
            QKV_OFF=self.q_size + self.kv_size,
            ROW_STRIDE=row_stride,
            D=d,
            BLOCK_D=block_d,
            WORDS=words,
            num_warps=4,
        )
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        del send

        q = torch.empty((ws * s, hd_q, d), dtype=torch.bfloat16, device=device)
        k = torch.empty((ws * s, hd_kv, d), dtype=torch.bfloat16, device=device)
        v = torch.empty((ws * s, hd_kv, d), dtype=torch.bfloat16, device=device)
        for out, hd, head_off in ((q, hd_q, 0), (k, hd_kv, hd_q), (v, hd_kv, hd_q + hd_kv)):
            _a2a_unpack_combined_kernel[(ws * s * hd,)](
                recv.view(torch.uint8),
                recv,
                out,
                s,
                H_ALL=h_all,
                HEAD_OFF=head_off,
                H_LOCAL=hd,
                D=d,
                BLOCK_D=block_d,
                WORDS=words,
                num_warps=4,
            )
        del recv
        return q, k, v

    @torch.no_grad()
    def _head_to_seq_gated_attn_fast(
        self,
        raw_out: torch.Tensor,
        lse0: torch.Tensor,
        sinks: torch.Tensor,
        s: int,
        ctx,
        gate: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        ws = parallel.world_size()
        h_total, d = self.num_heads_q, self.head_dim
        h_local = h_total // ws
        valid = ctx.valid
        if (
            ws <= 1
            or h_total % ws
            or not raw_out.is_cuda
            or raw_out.dtype != torch.bfloat16
            or not raw_out.is_contiguous()
            or raw_out.shape != (h_local, valid, d)
            or lse0.shape != (h_local, valid)
            or lse0.dtype != torch.float32
            or sinks.shape != (h_local,)
            or sinks.dtype != torch.float32
            or gate.shape != (s, h_total)
            or gate.dtype != torch.float32
            or not gate.is_contiguous()
            or ctx.inv_perm.dtype not in (torch.int64, torch.int32)
            or not ctx.inv_perm.is_contiguous()
            or d % 4 != 0
            or d == 0
            or valid <= 0
            or valid > ws * s
        ):
            return None
        lse0 = lse0.contiguous()
        sink_w = torch.sigmoid(lse0.T - sinks.float()).contiguous()
        words = d // 4 + 1
        nrows = ws * s * h_local
        send = torch.empty((ws, s, h_local, words), dtype=torch.int32, device=raw_out.device)
        recv = torch.empty_like(send)
        block = triton.next_power_of_2(d)
        warps = 8 if block >= 2048 else 4
        _a2a_pack_attn_rows_kernel[(nrows,)](
            raw_out,
            sink_w,
            send.view(torch.uint8),
            send,
            valid,
            H=h_local,
            D=d,
            WORDS=words,
            BLOCK_D=block,
            num_warps=warps,
        )
        del raw_out, lse0, sink_w
        dist.all_to_all_single(recv, send)
        del send
        out = torch.empty((s, h_total * d), dtype=torch.bfloat16, device=recv.device)
        _a2a_unpack_h2s_gated_kernel[(nrows,)](
            recv.view(torch.uint8),
            recv,
            ctx.inv_perm,
            gate,
            out,
            s,
            H_LOCAL=h_local,
            H_TOTAL=h_total,
            D=d,
            BLOCK_D=block,
            WORDS=words,
            num_warps=warps,
        )
        del recv
        return out

    @torch.no_grad()
    def _head_to_seq_gated_fast(
        self, x: torch.Tensor, s: int, ctx, gate: torch.Tensor
    ) -> Optional[torch.Tensor]:
        ws = parallel.world_size()
        h_total, d = self.num_heads_q, self.head_dim
        if (
            ws <= 1
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim != 3
            or x.shape[0] != ws * s
            or x.shape[1] != h_total // ws
            or x.shape[2] != d
            or gate.shape != (s, h_total)
            or gate.dtype != torch.float32
            or not gate.is_contiguous()
            or ctx.inv_perm.dtype not in (torch.int64, torch.int32)
            or not ctx.inv_perm.is_contiguous()
            or d % 4 != 0
            or d == 0
        ):
            return None
        x = x.contiguous()
        h_local = x.shape[1]
        words = d // 4 + 1
        nrows = ws * s * h_local
        send = torch.empty((ws, s, h_local, words), dtype=torch.int32, device=x.device)
        recv = torch.empty_like(send)
        block = triton.next_power_of_2(d)
        warps = 8 if block >= 2048 else 4
        _a2a_pack_rows_kernel[(nrows,)](
            x,
            send.view(torch.uint8),
            send,
            D=d,
            WORDS=words,
            BLOCK_D=block,
            num_warps=warps,
        )
        dist.all_to_all_single(recv, send)
        del send
        out = torch.empty((s, h_total * d), dtype=torch.bfloat16, device=x.device)
        _a2a_unpack_h2s_gated_kernel[(nrows,)](
            recv.view(torch.uint8),
            recv,
            ctx.inv_perm,
            gate,
            out,
            s,
            H_LOCAL=h_local,
            H_TOTAL=h_total,
            D=d,
            BLOCK_D=block,
            WORDS=words,
            num_warps=warps,
        )
        del recv
        return out

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        x_norm = _rms_norm_bf16_fast(x, self.pre_norm, ctx.sizes)
        g = self.linear_g(x_norm.float(), ctx.sizes)
        qkv = self.linear_qkv(x_norm, ctx.sizes)

        use_a2a = (
            self._use_fp8_a2a
            and parallel.world_size() > 1
            and qkv.is_cuda
            and qkv.dtype == torch.bfloat16
            and D % 4 == 0
        )
        qkv_packed = self._qkv_seq_to_head_fast(qkv, rope, ctx) if use_a2a else None
        if qkv_packed is not None:
            q, k, v = qkv_packed
            del qkv
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
            q = apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
            k = apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
            v = v.reshape(rows, G, D)[ctx.inv_perm]
            del qkv
            if use_a2a:
                q, k, v = _fp8_seq_to_head(q), _fp8_seq_to_head(k), _fp8_seq_to_head(v)
            else:
                q, k, v = parallel.seq_to_head(q), parallel.seq_to_head(k), parallel.seq_to_head(v)
        cb = getattr(ctx, "_fp8_after_attn_a2a", None)
        if cb is not None:
            ctx._fp8_after_attn_a2a = None
            cb()
        sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
        gate = torch.sigmoid(g)
        q_shape = q.shape
        raw = _cudnn_attention_raw(q, k, v, ctx.valid) if use_a2a else None
        out = None
        attn_out = None
        if raw is not None:
            del q, k, v
            raw_out, lse0 = raw
            del raw
            out = self._head_to_seq_gated_attn_fast(raw_out, lse0, sinks, rows, ctx, gate)
            if out is None:
                attn_out = _attention_from_raw(raw_out, lse0, q_shape, torch.bfloat16, sinks, ctx.valid)
                out = self._head_to_seq_gated_fast(attn_out, rows, ctx, gate)
            del raw_out, lse0
        else:
            attn_out = _attention_with_sinks_fast(q, k, v, sinks, ctx.valid)
            del q, k, v
            out = self._head_to_seq_gated_fast(attn_out, rows, ctx, gate) if use_a2a else None
        if out is None:
            if use_a2a:
                out = _fp8_head_to_seq(attn_out, rows)
            else:
                out = parallel.head_to_seq(attn_out)
            out = (out[ctx.perm].float() * gate.view(rows, H).float()[..., None]).flatten(1).bfloat16()
            del attn_out
        return self.linear_proj(out, ctx.sizes)


class FP8MLP(nn.Module):
    def __init__(self, orig: MLP) -> None:
        super().__init__()
        self.pre_norm = orig.pre_norm
        self.gate_up_proj = orig.gate_up_proj
        self.down_proj = orig.down_proj

    def forward(self, x: torch.Tensor, ctx) -> torch.Tensor:
        x_norm = _rms_norm_bf16_fast(x, self.pre_norm, ctx.sizes)
        gu = self.gate_up_proj(x_norm, ctx.sizes)
        if self.down_proj.is_fp8:
            hq, hs = swiglu7_quantize(gu, self.down_proj.in_features)
            return self.down_proj(None, ctx.sizes, xq=hq, xs=hs)
        return self.down_proj(swiglu7(gu).to(x_norm.dtype), ctx.sizes)


class FP8MoELayer(nn.Module):
    def __init__(self, orig: MoELayer) -> None:
        super().__init__()
        self.pre_norm = orig.pre_norm
        self.split_linear = orig.split_linear
        self.merge_linear = orig.merge_linear
        self.moe_mlp = orig.moe_mlp
        self.shared_gate_up_proj = orig.shared_gate_up_proj
        self.shared_down_proj = orig.shared_down_proj
        self.modality_gate_up_proj = orig.modality_gate_up_proj
        self.modality_down_proj = orig.modality_down_proj

    def _forward_parts(self, x: torch.Tensor, ctx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = _rms_norm_bf16_fast(x, self.pre_norm, ctx.sizes)
        uses_x_fp8 = (
            self.split_linear.is_fp8
            or self.shared_gate_up_proj.is_fp8
            or self.modality_gate_up_proj.is_fp8
        )
        xq, xs = quantize_fp8_rows(x_norm) if uses_x_fp8 else (None, None)

        split = self.split_linear(x_norm, xq=xq, xs=xs)
        routed_in = self.moe_mlp(split)
        del split
        if self.merge_linear.is_fp8:
            rq, rs = quantize_fp8_rows(routed_in)
            del routed_in
            routed = self.merge_linear(None, xq=rq, xs=rs)
            del rq, rs
        else:
            routed = self.merge_linear(routed_in)
            del routed_in

        shared_gu = self.shared_gate_up_proj(x_norm, xq=xq, xs=xs)
        if self.shared_down_proj.is_fp8:
            shared_hq, shared_hs = swiglu7_quantize(shared_gu, self.shared_down_proj.in_features)
            del shared_gu
            shared = self.shared_down_proj(None, xq=shared_hq, xs=shared_hs)
            del shared_hq, shared_hs
        else:
            shared = self.shared_down_proj(swiglu7(shared_gu).to(x_norm.dtype))
            del shared_gu

        modality_gu = self.modality_gate_up_proj(x_norm, ctx.sizes, xq=xq, xs=xs)
        del xq, xs
        if self.modality_down_proj.is_fp8:
            modality_hq, modality_hs = swiglu7_quantize(modality_gu, self.modality_down_proj.in_features)
            del modality_gu
            specific = self.modality_down_proj(None, ctx.sizes, xq=modality_hq, xs=modality_hs)
            del modality_hq, modality_hs
        else:
            specific = self.modality_down_proj(swiglu7(modality_gu).to(x_norm.dtype), ctx.sizes)
            del modality_gu
        return routed, shared, specific

    def forward(self, x: torch.Tensor, ctx) -> torch.Tensor:
        routed, shared, specific = self._forward_parts(x, ctx)
        return routed + (shared + specific)


# ---------------------------------------------------------------------------
# Layer quantization entry point
# ---------------------------------------------------------------------------


def _is_fp8_replaced(child: nn.Module) -> bool:
    return isinstance(
        child,
        (
            FP8ShardedGroupedLinear,
            FP8MultiHeadMoE,
            FP8Attention,
            FP8MLP,
            FP8MoELayer,
            FastHyperConnection,
        ),
    )


def _build_layer_state(layer: TransformerLayer) -> None:
    linears: list[FP8ShardedGroupedLinear] = []
    seen: set[int] = set()
    for mod in layer.modules():
        if isinstance(mod, FP8ShardedGroupedLinear) and id(mod) not in seen:
            seen.add(id(mod))
            linears.append(mod)
    if not linears:
        return
    if getattr(layer, "_fp8_state", None) is not None and all(lin.layer_state is not None for lin in linears):
        return

    offset = 0
    for lin in linears:
        offset = (offset + 127) // 128 * 128
        lin.offset = offset
        offset += lin.nbytes
    total_bytes = (offset + 127) // 128 * 128

    ws = parallel.world_size()
    rank = parallel.rank()
    resident = getattr(layer, "layer_idx", None) in _RESIDENT_DENSE_LAYERS
    chunk = ((total_bytes + ws - 1) // ws + 127) // 128 * 128
    padded = chunk * ws
    device = linears[0]._pending.device
    full_u8 = torch.empty(total_bytes if resident else padded, dtype=torch.uint8, device=device)
    for lin in linears:
        pending = lin._pending
        if pending is None:
            raise RuntimeError("attempted to build a dense layer state twice")
        flat = pending.reshape(-1)
        full_u8[lin.offset : lin.offset + lin.nbytes].view(lin.storage_dtype).copy_(flat)
        lin._pending = None

    if resident:
        state = FP8LayerState(total_bytes, total_bytes, ws, resident=True)
        state.shard_qw = full_u8
    else:
        state = FP8LayerState(padded, chunk, ws)
        shard = full_u8[rank * chunk : (rank + 1) * chunk].clone() if ws > 1 else full_u8
        state.shard_qw = shard
    for lin in linears:
        lin.layer_state = state
    layer._fp8_state = state


def _dense_precision(layer_idx: Optional[int], name: str, orig: GroupedLinear) -> str:
    """Select FP8 or BF16 for a dense block; FP32 projections stay FP32 for mHC/gate parity."""
    if orig.weight.dtype == torch.float32:
        return "fp32"
    if name.startswith(("shared_", "modality_")):
        return "fp8"
    if name == "linear_qkv" and layer_idx is not None and layer_idx >= _ATTN_QKV_FP8_MIN_LAYER:
        return "fp8"
    if name == "linear_proj" and layer_idx is not None and layer_idx >= _ATTN_PROJ_FP8_MIN_LAYER:
        return "fp8"
    if (
        name in ("split_linear", "merge_linear")
        and layer_idx is not None
        and layer_idx >= _MOE_SPLIT_MERGE_FP8_MIN_LAYER
    ):
        return "fp8"
    if name in ("gate_up_proj", "down_proj") and layer_idx in _MLP_FP8_LAYERS:
        return "fp8"
    return "bf16"


def _convert_children(module: nn.Module, layer_idx: Optional[int] = None) -> None:
    if layer_idx is None:
        layer_idx = getattr(module, "layer_idx", None)
    for name, child in list(module.named_children()):
        if _is_fp8_replaced(child):
            continue
        if isinstance(child, MultiHeadMoE):
            setattr(module, name, FP8MultiHeadMoE(child, layer_idx))
        elif isinstance(child, GroupedLinear):
            if child.weight.dtype == torch.float32:
                setattr(module, name, FP8ShardedGroupedLinear(child, quant="fp32"))
            elif child.weight.dtype == torch.bfloat16:
                quant = _dense_precision(layer_idx, name, child)
                if quant == "fp8" and (child.in_features % 16 or child.out_features % 16):
                    quant = "bf16"
                setattr(module, name, FP8ShardedGroupedLinear(child, quant=quant))
        elif isinstance(child, Attention):
            _convert_children(child, layer_idx)
            setattr(module, name, FP8Attention(child, layer_idx))
        elif isinstance(child, MLP):
            _convert_children(child, layer_idx)
            setattr(module, name, FP8MLP(child))
        elif isinstance(child, MoELayer):
            _convert_children(child, layer_idx)
            setattr(module, name, FP8MoELayer(child))
        elif isinstance(child, HyperConnection):
            _convert_children(child, layer_idx)
            setattr(module, name, FastHyperConnection(child))
        elif isinstance(child, TransformerLayer):
            quantize_layer_fp8_(child)
        else:
            _convert_children(child, layer_idx)


@torch.no_grad()
def quantize_layer_fp8_(layer: nn.Module) -> nn.Module:
    """Replace BF16 block linears/MoEs/attention/MLP with the native SM90 FP8 implementation in place."""
    _convert_children(layer)
    if isinstance(layer, TransformerLayer):
        _build_layer_state(layer)
    return layer
