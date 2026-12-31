"""SM103 (Blackwell B300) Token-Level SparseEngine Runtime & Overlay for RBA-MAGI-2.

Implements the decoupled three-granularity SparseEngine pipeline on 8x SM103 (Blackwell B300)
for long-context MAGI-2 (e.g., 15s 720p@25fps / 342K video tokens) on top of
AGY-Hybrid-ShardedKV (S8):

  - Partition: Native 64Q / 8KV GQA throughout with deterministic Mahalanobis covariance-aware
    clustering and cross-step centroid, covariance metric, and permutation reuse.
  - Selection (1-Token -> 64-Key Block): Zero-spill SUB=32 fused Q permute + 4 PC Sub-Q
    representatives per 256-row tile, per-representative coarse-centroid LSE calibration,
    Blackwell tcgen05 FP8 token-level scoring reduced via LogSumExp to 64-key block scores,
    and zero-sync CUDA 1-warp-per-row bounded global KKT allocation + FA4 index packing.
  - Exact Compute (256x64 BF16 FA4) & Tail Compensation (512-Key Coarse Centroid):
    Blackwell 2-CTA FlashAttention-4 BlockSparse (256x64) alongside parallel 512-key coarse
    centroid tail compensation (GQA-8 packed CTA kernel) and 100% dense Audio + Text branches,
    merged in shared online softmax retaining MAGI-2's native learnable sinks.
  - Also includes an optional pure 1-token discrete Gather-KV backend (``backend="gather"``).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
import os
from typing import Any

import torch
from torch import Tensor

from .fa4_tok_sm103 import (
    fa4_block_sparse_attend,
    kkt_pack_fa4_blocks_sm103,
    merge_tail_sm103,
    score_tok_to_blk_sm103,
)
from .gather_sm103 import bivar_tn_bias_sm103_, gather_kv_extra_sm103
from .select_sm103 import kkt_threshold_sm103, score_subq_bitmask_sm103

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


def _get_dense_fa4_deps():
    from flash_attn.cute.interface import flash_attn_func
    from rba_magi2.kernels.attnopt import _finish
    return flash_attn_func, _finish


def _get_cov_kmeans_deps():
    from magi_sparse.protect.se.lib.partition.covariance import cov_aligned_kmeans
    from magi_sparse.protect.stable_cov import fixed_cov
    return cov_aligned_kmeans, fixed_cov


# ---------------------------------------------------------------------------
# Fused GQA Preprocessing Triton Kernels (64Q / 8KV native, zero host sync)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _q_perm_mean_ex2_sm103_kernel(
        Q_ptr, PERM_ptr, PERM_PAD_ptr, QP_ptr, QM_ptr, QEX2_ptr, U0_ptr,
        QLO_ptr, QHI_ptr, SQLO_ptr, SQHI_ptr, Q2_ptr, QPEX2_ptr,
        vq, nq, Hq, scale,
        sq_l, sq_h,
        sqp_l, sqp_h,
        WRITE_TOUR: tl.constexpr,
        EMIT_FP8: tl.constexpr,
        EMIT_QPEX2: tl.constexpr,
        SUB: tl.constexpr,
        D: tl.constexpr,
    ):
        """Zero-spill SUB=32 fused Q permute + perm_pad + (qm, qex2) + u0 (or direct tour-half q_lo/q_hi)."""
        blk = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        rd = tl.arange(0, D)
        base_r = blk * 128

        acc = tl.zeros([D], dtype=tl.float32)
        acc2 = tl.zeros([D], dtype=tl.float32)
        acc_lo = tl.zeros([D], dtype=tl.float32)
        acc_hi = tl.zeros([D], dtype=tl.float32)
        cnt = tl.zeros([], dtype=tl.int32)
        cnt_lo = tl.zeros([], dtype=tl.int32)
        cnt_hi = tl.zeros([], dtype=tl.int32)

        for off in tl.static_range(0, 128, SUB):
            r = base_r + off + tl.arange(0, SUB)
            in_v = r < vq
            r64 = r.to(tl.int64)
            src = tl.load(PERM_ptr + h * vq + r64, mask=in_v, other=-1)
            tl.store(PERM_PAD_ptr + h * (nq * 128) + r64, src)
            valid = in_v & (src >= 0)
            src64 = tl.where(valid, src, 0).to(tl.int64)
            x = tl.load(Q_ptr + src64[:, None] * sq_l + h * sq_h + rd[None, :], mask=valid[:, None], other=0.0)
            tl.store(QP_ptr + r64[:, None] * sqp_l + h * sqp_h + rd[None, :], x)
            xf = x.to(tl.float32)
            acc += tl.sum(xf, axis=0)
            acc2 += tl.sum(xf * xf, axis=0)
            c_sub = tl.sum(valid.to(tl.int32), axis=0)
            cnt += c_sub
            if off < 64:
                acc_lo += tl.sum(xf, axis=0)
                cnt_lo += c_sub
            else:
                acc_hi += tl.sum(xf, axis=0)
                cnt_hi += c_sub

        inv_cnt = 1.0 / tl.maximum(cnt, 1)
        mu = acc * inv_cnt
        ex2 = acc2 * inv_cnt
        qlo = tl.where(cnt_lo > 0, acc_lo * (1.0 / tl.maximum(cnt_lo, 1)), mu)
        qhi = tl.where(cnt_hi > 0, acc_hi * (1.0 / tl.maximum(cnt_hi, 1)), mu)

        row_id = h * nq + blk
        m_off = row_id * D + rd
        tl.store(QM_ptr + m_off, mu)
        tl.store(QEX2_ptr + m_off, ex2)
        if WRITE_TOUR:
            q2_base = row_id * (2 * D) + rd
            qlo_bf = qlo.to(Q2_ptr.dtype.element_ty)
            qhi_bf = qhi.to(Q2_ptr.dtype.element_ty)
            tl.store(Q2_ptr + q2_base, qlo_bf)
            tl.store(Q2_ptr + q2_base + D, qhi_bf)
            if EMIT_QPEX2:
                tl.store(QPEX2_ptr + m_off, 0.5 * (qlo * qlo + qhi * qhi))
            if EMIT_FP8:
                ql_f = qlo_bf.to(tl.float32)
                qh_f = qhi_bf.to(tl.float32)
                sc_lo = tl.maximum(tl.max(tl.abs(ql_f), axis=0) * (1.0 / 448.0), 1e-12)
                sc_hi = tl.maximum(tl.max(tl.abs(qh_f), axis=0) * (1.0 / 448.0), 1e-12)
                tl.store(QLO_ptr + m_off, tl.minimum(tl.maximum(ql_f * (1.0 / sc_lo), -448.0), 448.0).to(tl.float8e4nv))
                tl.store(QHI_ptr + m_off, tl.minimum(tl.maximum(qh_f * (1.0 / sc_hi), -448.0), 448.0).to(tl.float8e4nv))
                tl.store(SQLO_ptr + row_id, sc_lo * scale)
                tl.store(SQHI_ptr + row_id, sc_hi * scale)
            else:
                tl.store(QLO_ptr + m_off, qlo_bf)
                tl.store(QHI_ptr + m_off, qhi_bf)
        else:
            u0 = qlo - qhi
            unorm = tl.sqrt(tl.sum(u0 * u0, axis=0)) + 1e-8
            tl.store(U0_ptr + m_off, u0 * (1.0 / unorm))

    @triton.jit
    def _q_pc_emit_sm103_kernel(
        QP_ptr, QM_ptr, U0_ptr,
        QLO_ptr, QHI_ptr, SQLO_ptr, SQHI_ptr, Q2_ptr, QPEX2_ptr,
        vq, nq, Hq, scale,
        sqp_l, sqp_h,
        EMIT_FP8: tl.constexpr,
        EMIT_QPEX2: tl.constexpr,
        SUB: tl.constexpr,
        D: tl.constexpr,
    ):
        """Zero-spill SUB=32 1-iter principal-component bisection emitting q_lo/q_hi (BF16 or FP8) + q2 + q_proto_ex2."""
        blk = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        rd = tl.arange(0, D)
        base_r = blk * 128
        row_id = h * nq + blk
        m_off = row_id * D + rd
        mu = tl.load(QM_ptr + m_off).to(tl.float32)
        u = tl.load(U0_ptr + m_off).to(tl.float32)

        unew = tl.zeros([D], dtype=tl.float32)
        for off in tl.static_range(0, 128, SUB):
            r = base_r + off + tl.arange(0, SUB)
            valid = r < vq
            r64 = r.to(tl.int64)
            x = tl.load(QP_ptr + r64[:, None] * sqp_l + h * sqp_h + rd[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            dq = tl.where(valid[:, None], x - mu[None, :], 0.0)
            proj = tl.sum(dq * u[None, :], axis=1)
            unew += tl.sum(dq * proj[:, None], axis=0)
        unorm = tl.sqrt(tl.sum(unew * unew, axis=0))
        u = tl.where(unorm > 1e-8, unew * (1.0 / tl.maximum(unorm, 1e-8)), u)

        sum_hi = tl.zeros([D], dtype=tl.float32)
        sum_lo = tl.zeros([D], dtype=tl.float32)
        cnt_hi = tl.zeros([], dtype=tl.int32)
        cnt_lo = tl.zeros([], dtype=tl.int32)
        for off in tl.static_range(0, 128, SUB):
            r = base_r + off + tl.arange(0, SUB)
            valid = r < vq
            r64 = r.to(tl.int64)
            x = tl.load(QP_ptr + r64[:, None] * sqp_l + h * sqp_h + rd[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            dq = tl.where(valid[:, None], x - mu[None, :], 0.0)
            proj = tl.sum(dq * u[None, :], axis=1)
            m_hi = valid & (proj >= 0.0)
            m_lo = valid & (proj < 0.0)
            sum_hi += tl.sum(tl.where(m_hi[:, None], x, 0.0), axis=0)
            sum_lo += tl.sum(tl.where(m_lo[:, None], x, 0.0), axis=0)
            cnt_hi += tl.sum(m_hi.to(tl.int32), axis=0)
            cnt_lo += tl.sum(m_lo.to(tl.int32), axis=0)

        qhi = tl.where(cnt_hi > 0, sum_hi * (1.0 / tl.maximum(cnt_hi, 1)), mu)
        qlo = tl.where(cnt_lo > 0, sum_lo * (1.0 / tl.maximum(cnt_lo, 1)), mu)
        qlo_bf = qlo.to(Q2_ptr.dtype.element_ty)
        qhi_bf = qhi.to(Q2_ptr.dtype.element_ty)
        q2_base = row_id * (2 * D) + rd
        tl.store(Q2_ptr + q2_base, qlo_bf)
        tl.store(Q2_ptr + q2_base + D, qhi_bf)
        if EMIT_QPEX2:
            tl.store(QPEX2_ptr + m_off, 0.5 * (qlo * qlo + qhi * qhi))
        if EMIT_FP8:
            ql_f = qlo_bf.to(tl.float32)
            qh_f = qhi_bf.to(tl.float32)
            sc_lo = tl.maximum(tl.max(tl.abs(ql_f), axis=0) * (1.0 / 448.0), 1e-12)
            sc_hi = tl.maximum(tl.max(tl.abs(qh_f), axis=0) * (1.0 / 448.0), 1e-12)
            tl.store(QLO_ptr + m_off, tl.minimum(tl.maximum(ql_f * (1.0 / sc_lo), -448.0), 448.0).to(tl.float8e4nv))
            tl.store(QHI_ptr + m_off, tl.minimum(tl.maximum(qh_f * (1.0 / sc_hi), -448.0), 448.0).to(tl.float8e4nv))
            tl.store(SQLO_ptr + row_id, sc_lo * scale)
            tl.store(SQHI_ptr + row_id, sc_hi * scale)
        else:
            tl.store(QLO_ptr + m_off, qlo_bf)
            tl.store(QHI_ptr + m_off, qhi_bf)

    @triton.jit
    def _kv_perm_stats_gqa_sm103_kernel(
        KV_ptr, KPERM_ptr, KP_ptr, VP_ptr,
        EK_ptr, EV_ptr, KVAR_ptr,
        KFP8_ptr, SK_ptr,
        VBIAS_ptr, VBSUM_ptr, VNSUM_ptr,
        Lk, Lk_pad, V_blocks, nk_all, Hkv,
        skv_l, skv_h,
        skp_l, skp_h,
        SUB: tl.constexpr,
        D: tl.constexpr,
        HAS_PERM: tl.constexpr,
        COMPUTE_VAR: tl.constexpr,
        EMIT_FP8: tl.constexpr,
        COMPUTE_VBIAS: tl.constexpr,
        COMPUTE_VNORM: tl.constexpr,
    ):
        """1-launch fused GQA (8 KV heads!) K/V permute + centroids + var + FP8 K + vbias."""
        blk = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        rd = tl.arange(0, D)
        base = blk * 128
        is_video_blk = blk < V_blocks
        V_aligned = V_blocks * 128

        ak = tl.zeros([D], dtype=tl.float32)
        ak2 = tl.zeros([D], dtype=tl.float32)
        av = tl.zeros([D], dtype=tl.float32)
        amax_k = tl.zeros([], dtype=tl.float32)
        cnt = tl.zeros([], dtype=tl.int32)

        kp_base = KP_ptr + hk * skp_h
        vp_base = VP_ptr + hk * skp_h

        for off in tl.static_range(0, 128, SUB):
            r = base + off + tl.arange(0, SUB)
            m = r < Lk
            r64 = r.to(tl.int64)
            if HAS_PERM:
                in_v = r < V_aligned
                src = tl.where(in_v, tl.load(KPERM_ptr + hk * V_aligned + r64, mask=in_v, other=0), r).to(tl.int64)
            else:
                src = r64
            xk = tl.load(KV_ptr + src[:, None] * skv_l + hk * skv_h + rd[None, :], mask=m[:, None], other=0.0)
            xv = tl.load(KV_ptr + src[:, None] * skv_l + (Hkv + hk) * skv_h + rd[None, :], mask=m[:, None], other=0.0)
            tl.store(kp_base + r64[:, None] * skp_l + rd[None, :], xk, mask=m[:, None])
            tl.store(vp_base + r64[:, None] * skp_l + rd[None, :], xv, mask=m[:, None])
            xkf = xk.to(tl.float32)
            xvf = xv.to(tl.float32)
            ak += tl.sum(xkf, axis=0)
            if COMPUTE_VAR:
                ak2 += tl.sum(xkf * xkf, axis=0)
            if EMIT_FP8:
                amax_k = tl.maximum(amax_k, tl.max(tl.abs(xkf)))
            av += tl.sum(xvf, axis=0)
            cnt += tl.sum(m.to(tl.int32), axis=0)

        inv_cnt = 1.0 / tl.maximum(cnt, 1)
        mu_k = ak * inv_cnt
        mu_v = av * inv_cnt
        if is_video_blk:
            c_off = (hk * V_blocks + blk) * D + rd
            tl.store(EK_ptr + c_off, mu_k.to(EK_ptr.dtype.element_ty))
            tl.store(EV_ptr + c_off, mu_v.to(EV_ptr.dtype.element_ty))
            if COMPUTE_VAR:
                var_k = tl.maximum(ak2 * inv_cnt - mu_k * mu_k, 0.0)
                tl.store(KVAR_ptr + c_off, var_k)

        if EMIT_FP8:
            sc = tl.maximum(amax_k * (1.0 / 448.0), 1e-12)
            inv_sc = 1.0 / sc
            tl.store(SK_ptr + hk * nk_all + blk, sc)
            kfp8_base = KFP8_ptr + hk * Lk_pad * D
            for off in tl.static_range(0, 128, SUB):
                r = base + off + tl.arange(0, SUB)
                m = r < Lk
                mp = r < Lk_pad
                r64 = r.to(tl.int64)
                xkf = tl.load(kp_base + r64[:, None] * skp_l + rd[None, :], mask=m[:, None], other=0.0).to(tl.float32)
                xq = tl.minimum(tl.maximum(xkf * inv_sc, -448.0), 448.0).to(tl.float8e4nv)
                xq = tl.where(m[:, None], xq, tl.zeros([SUB, D], dtype=tl.float8e4nv))
                tl.store(kfp8_base + r64[:, None] * D + rd[None, :], xq, mask=mp[:, None])

        if COMPUTE_VBIAS:
            blk_sum = tl.zeros([], dtype=tl.float32)
            vn_sum = tl.zeros([], dtype=tl.float32)
            for off in tl.static_range(0, 128, SUB):
                r = base + off + tl.arange(0, SUB)
                m = r < Lk
                r64 = r.to(tl.int64)
                xvf = tl.load(vp_base + r64[:, None] * skp_l + rd[None, :], mask=m[:, None], other=0.0).to(tl.float32)
                diff = xvf - mu_v[None, :]
                l2 = tl.sqrt(tl.maximum(tl.sum(diff * diff, axis=1), 1e-12))
                lv = tl.log(tl.maximum(l2, 1e-6))
                tl.store(VBIAS_ptr + hk * Lk_pad + r64, lv, mask=m)
                blk_sum += tl.sum(tl.where(m, lv, 0.0), axis=0)
                if COMPUTE_VNORM:
                    vn = tl.log(tl.maximum(tl.sqrt(tl.maximum(tl.sum(xvf * xvf, axis=1), 1e-12)), 1e-6))
                    vn_sum += tl.sum(tl.where(m, vn, 0.0), axis=0)
            tl.atomic_add(VBSUM_ptr + hk, blk_sum)
            if COMPUTE_VNORM:
                tl.atomic_add(VNSUM_ptr + hk, vn_sum)

    @triton.jit
    def _center_vbias_gqa_kernel(VBIAS_ptr, VBSUM_ptr, Lk, Lk_pad, beta, BLOCK: tl.constexpr):
        blk = tl.program_id(0)
        hk = tl.program_id(1).to(tl.int64)
        r = blk * BLOCK + tl.arange(0, BLOCK)
        m = r < Lk
        mp = r < Lk_pad
        mean = tl.load(VBSUM_ptr + hk) * (1.0 / Lk)
        off = hk * Lk_pad + r.to(tl.int64)
        val = tl.load(VBIAS_ptr + off, mask=m, other=0.0)
        tl.store(VBIAS_ptr + off, tl.where(m, (val - mean) * beta, 0.0), mask=mp)

    @triton.jit
    def _k_sub_gather_gqa_kernel(
        KP_ptr, KB_ptr, IDX_ptr, KSUB_ptr, KBSUB_ptr,
        Lk, Lk_pad, Lsub,
        HAS_KB: tl.constexpr, D: tl.constexpr,
    ):
        j = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        idx = tl.load(IDX_ptr + j).to(tl.int64)
        rd = tl.arange(0, D)
        x = tl.load(KP_ptr + (hk * Lk + idx) * D + rd)
        tl.store(KSUB_ptr + (hk * Lsub + j) * D + rd, x)
        if HAS_KB:
            tl.store(KBSUB_ptr + hk * Lsub + j, tl.load(KB_ptr + hk * Lk_pad + idx))

    @triton.jit
    def _subq2_lse_gqa_bf16_kernel(
        S2_ptr, KB_ptr, SC_OUT_ptr, LSE0_ptr, DLSE_ptr,
        nq, Lsub, scale,
        gqa: tl.constexpr,
        HAS_KB: tl.constexpr,
        BL: tl.constexpr,
    ):
        """1-launch fused 2-proto scale + per-proto LSE + Sub-Q combine + GQA k_bias -> BF16 [Hq, nq, Lsub]."""
        row = tl.program_id(0).to(tl.int64)
        h = row // nq
        hk = h // gqa
        j = tl.arange(0, BL)
        m = j < Lsub
        base2 = row * 2 * Lsub
        s0 = tl.load(S2_ptr + base2 + j, mask=m, other=0.0).to(tl.float32) * scale
        s1 = tl.load(S2_ptr + base2 + Lsub + j, mask=m, other=0.0).to(tl.float32) * scale

        s0m = tl.where(m, s0, -1e30)
        m0 = tl.max(s0m, axis=0)
        lse0 = m0 + tl.log(tl.maximum(tl.sum(tl.where(m, tl.exp(s0m - m0), 0.0), axis=0), 1e-30))
        s1m = tl.where(m, s1, -1e30)
        m1 = tl.max(s1m, axis=0)
        lse1 = m1 + tl.log(tl.maximum(tl.sum(tl.where(m, tl.exp(s1m - m1), 0.0), axis=0), 1e-30))

        tl.store(LSE0_ptr + row, lse0)
        tl.store(DLSE_ptr + row, lse0 - lse1)

        a = s0 - lse0
        b = s1 - lse1
        t = tl.maximum(1.0 - 0.34 * tl.abs(a - b), 0.0)
        sc = tl.maximum(a, b) + 0.69314718 * (t * t)
        if HAS_KB:
            sc = sc + tl.load(KB_ptr + hk * Lsub + j, mask=m, other=0.0).to(tl.float32)
        tl.store(SC_OUT_ptr + row * Lsub + j, sc.to(tl.bfloat16), mask=m)


# ---------------------------------------------------------------------------
# Configuration & 15s S8 Presets
# ---------------------------------------------------------------------------

@dataclass
class SM103TokenConfig:
    """Configuration for SM103 Token-Level SparseEngine on MAGI-2.

    Supports two execution backends sharing the same SM103 FP8 token-level scoring:
      - ``backend="fa4_tok"`` (recommended SM103 default):
        Evaluates every individual key token via 4 fine PC Sub-Q prototypes + per-token
        value-residual ``k_bias`` on Blackwell ``tcgen05`` FP8, reduces per fine ``fa4_bn``
        block (``64`` / ``128`` / ``32``) via ``tok_lse`` (or ``tok_max``), runs Blackwell
        2-CTA FA4 ``BlockSparse (256, fa4_bn)`` at ~1,300-1,540 TFLOPS, and fuses Bivariate
        Truncated-Normal 128-key tail merge + MAGI-2 sinks/gate/scatter!
      - ``backend="gather"``:
        Pure 1-token discrete Gather-KV (``score_subq_bitmask_sm103`` + CUDA ``uint4`` warp
        unpack + ``gather_kv_extra_sm103``).
    """

    name: str = "token_fast"
    backend: str = "fa4_tok"  # "fa4_tok" (Blackwell 2-CTA FA4) or "gather" (pure 1-token gather)
    fa4_bn: int = 64          # fine K-block size for fa4_tok: 64, 128, or 32
    tok_reduce: str = "lse"   # "lse" or "max" per-block reduction of exact token scores
    # Step -> layer -> density map; or synthesized from sparse_steps/sparse_layers/density/step_factors
    sparse_steps: tuple[int, ...] = (1, 2, 3, 4, 7, 11, 15)
    sparse_layers: tuple[int, ...] = tuple(range(1, 39))
    density: float = 0.11
    step_densities: dict[int, float] = field(default_factory=dict)
    step_layers: dict[int, tuple[int, ...]] = field(default_factory=dict)
    layer_factors: dict[int, float] = field(default_factory=dict)
    custom_table: dict[str, float] = field(default_factory=dict)  # optional exact "step.layer": d
    # Partitioning & cross-step reuse
    cluster_q: bool = True
    cluster_k: bool = True
    k_clusters_q: int = 384
    k_clusters_k: int = 192
    km_cold_iters: int = 3
    km_warm_iters: int = 1
    km_update_every: int = 1
    k_km_update_every: int = 1
    km_warm_sub_iters: int = 1
    reuse_q_perm: bool = False
    max_warm_step_gap: int = 1  # fresh k-means when step jump > gap (e.g. S8 jumps 4->7->11->15)
    # Selection & scoring
    subq_mode: str = "pc"     # "pc" or "tour_half"
    subq_fp8: bool = True     # score-only FP8 E4M3 on SM103 tcgen05 (attention stays 100% pure BF16!)
    per_proto_lse: bool = True  # calibrate each of the 4 Sub-Q prototypes by centroid LSE before combining!
    beta_kbias: float = 0.0     # optional intra-block per-token residual bias (0.0 recommended for fa4_tok)
    beta_blk_bias: float = 0.20 # cross-head + inter-block value deviation bias
    kkt_mode: str = "bounded_global"  # "bounded_global" (per-row [lo,hi] + exact global KKT) or "per_head"
    d_row_min: float = 0.15
    d_row_min_frac: float = 0.70
    d_row_max_mult: float = 2.2
    kkt_cross_head: bool = True
    kkt_cross_vnorm: bool = False
    d_head_min: float = 0.05
    d_cap_max: float = 0.55
    sp_rank_balance: bool = True  # balance SP rank-7 audio/text suffix density (eliminates rank-7 barrier bubble!)
    thresh_samples: int = 2048
    # Tail compensation
    tail_mode: str = "raw"           # "raw" (unbiased exact centroid mass), "trunc_normal", "none"
    tail_blk: int = 128              # 128 (2,671 sharp centroids) or 256 (1,336 centroids)
    tail_alpha: float = 1.0
    tn_c_sig: float = 0.5
    tn_sig2_cap: float = 2.0
    tn_bivar: bool = True
    tn_rho: float = 1.0
    # Kernel tuning
    select_bm: int = 64
    select_k_blks_per_cta: int = 128
    merge_bm: int = 128
    merge_bn: int = 128
    merge_warps: int = 8
    merge_stages: int = 2
    gather_bn: int = 128
    gather_bn_extra: int = 64
    gather_warps: int = 8
    gather_stages: int = 2
    head_lpt: bool = True
    profile: bool = False

    def build_table(self) -> dict[tuple[int, int], float]:
        if self.custom_table:
            out: dict[tuple[int, int], float] = {}
            for k, v in self.custom_table.items():
                s_str, l_str = str(k).split(".")
                out[(int(s_str), int(l_str))] = max(0.03, min(0.95, float(v)))
            return out
        table: dict[tuple[int, int], float] = {}
        for s in self.sparse_steps:
            base_d = float(self.step_densities.get(s, self.density))
            layers_s = self.step_layers.get(s, self.sparse_layers)
            for l in layers_s:
                lf = float(self.layer_factors.get(l, 1.0))
                table[(int(s), int(l))] = max(0.03, min(0.95, base_d * lf))
        return table

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SM103TokenConfig":
        kw = dict(d)
        if "sparse_steps" in kw:
            kw["sparse_steps"] = tuple(int(x) for x in kw["sparse_steps"])
        if "sparse_layers" in kw:
            kw["sparse_layers"] = tuple(int(x) for x in kw["sparse_layers"])
        if "step_densities" in kw and isinstance(kw["step_densities"], dict):
            kw["step_densities"] = {int(k): float(v) for k, v in kw["step_densities"].items()}
        if "step_layers" in kw and isinstance(kw["step_layers"], dict):
            kw["step_layers"] = {int(k): tuple(int(x) for x in v) for k, v in kw["step_layers"].items()}
        if "layer_factors" in kw and isinstance(kw["layer_factors"], dict):
            kw["layer_factors"] = {int(k): float(v) for k, v in kw["layer_factors"].items()}
        if "custom_table" in kw and isinstance(kw["custom_table"], dict):
            kw["custom_table"] = {str(k): float(v) for k, v in kw["custom_table"].items()}
        return cls(**kw)


def _u_shape_layers(layers: tuple[int, ...], edge_boost: float = 1.25) -> dict[int, float]:
    """Give early/late boundary layers slightly more budget, middle layers slightly less (mean = 1.0)."""
    if not layers:
        return {}
    lo, hi = min(layers), max(layers)
    mid = 0.5 * (lo + hi)
    span = max(1.0, 0.5 * (hi - lo))
    raw = {l: 1.0 + (edge_boost - 1.0) * (abs(l - mid) / span) ** 2 for l in layers}
    mean_v = sum(raw.values()) / len(raw)
    return {l: v / mean_v for l, v in raw.items()}


def _magi2_layer_factors(
    layers: tuple[int, ...],
    *,
    l0_w: float = 4.5,
    l39_w: float = 3.2,
    l138_w: float = 1.45,
) -> dict[int, float]:
    """Empirically tuned MAGI-2 40L sensitivity profile (mean = 1.0):
    protects boundary/output layers (L0, L39, L1, L38, L28..37) while compressing L6..14 tightly."""
    if not layers:
        return {}
    raw: dict[int, float] = {}
    for l in layers:
        if l == 0:
            raw[l] = l0_w
        elif l == 39:
            raw[l] = l39_w
        elif l in (1, 38):
            raw[l] = l138_w
        elif l <= 5:
            raw[l] = 1.15
        elif 6 <= l <= 14:
            raw[l] = 0.65
        elif 15 <= l <= 17:
            raw[l] = 0.85
        elif 18 <= l <= 27:
            raw[l] = 1.00
        else:  # 28..37
            raw[l] = 1.08
    mean_v = sum(raw.values()) / len(raw)
    return {l: round(v / mean_v, 4) for l, v in raw.items()}


def _load_protect10_table() -> dict[str, float]:
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "protect", "protect_10.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            return {str(k): float(v) for k, v in json.load(f).items()}
    return {}


_L40 = tuple(range(0, 40))
_L39_NO0 = tuple(range(1, 40))
_L38_MID = tuple(range(1, 39))

# S8 active full steps are {0, 1, 2, 3, 4, 7, 11, 15}; capture anchors are {4, 7, 11}.
# Real-weight 15s (378f, 720p@25fps) 8x SM103 presets:
#   - token_hifi:     107.54s (1.17x vs S8 / 2.29x vs Dense), matched 104-call schedule (2-scene vs Dense: 31.93 dB Video, +18.15 dB Audio)
#   - token_balanced:  64.60s (1.95x vs S8 / 3.81x vs Dense), 4-scene vs S8 Dense: 24.80 dB Video, +11.13 dB Audio (L0 dense 5 steps, S0+S1 dense)
#   - token_fast:      61.83s (2.03x vs S8 / 3.98x vs Dense), 4-scene vs S8 Dense: 23.89 dB Video, +10.51 dB Audio (L0 dense 4 steps, S0+S1 dense)
#   - token_ultrafast: Step 0 dense, S1..15 sparse with raw GQA-8 512-key centroid tail
PRESETS: dict[str, SM103TokenConfig] = {
    "token_hifi": SM103TokenConfig(
        name="token_hifi",
        backend="fa4_tok",
        fa4_bn=64,
        tok_reduce="lse",
        custom_table=_load_protect10_table(),
        subq_mode="pc",
        subq_fp8=True,
        per_proto_lse=True,
        beta_kbias=0.0,
        beta_blk_bias=0.20,
        kkt_mode="bounded_global",
        d_row_min=0.15,
        d_row_min_frac=0.70,
        d_row_max_mult=2.2,
        sp_rank_balance=True,
        k_clusters_k=192,
        km_cold_iters=3,
        km_warm_iters=1,
        km_update_every=1,
        k_km_update_every=1,
        reuse_q_perm=False,
        max_warm_step_gap=1,
        tail_mode="raw",
        tail_blk=128,
    ),
    "token_balanced": SM103TokenConfig(
        name="token_balanced",
        backend="fa4_tok",
        fa4_bn=64,
        tok_reduce="lse",
        sparse_steps=(2, 3, 4, 7, 11, 15),
        sparse_layers=_L39_NO0,
        step_layers={2: _L39_NO0, 3: _L39_NO0, 4: _L39_NO0, 7: _L39_NO0, 11: _L39_NO0, 15: _L40},
        density=0.095,
        step_densities={2: 0.17, 3: 0.08, 4: 0.10, 7: 0.10, 11: 0.085, 15: 0.055},
        layer_factors=_magi2_layer_factors(_L40, l0_w=2.0, l39_w=3.5, l138_w=1.45),
        subq_mode="pc",
        subq_fp8=True,
        per_proto_lse=True,
        beta_kbias=0.0,
        beta_blk_bias=0.20,
        kkt_mode="bounded_global",
        d_row_min=0.14,
        d_row_min_frac=0.68,
        d_row_max_mult=2.2,
        sp_rank_balance=True,
        k_clusters_q=128,
        k_clusters_k=112,
        km_cold_iters=2,
        km_warm_iters=1,
        km_update_every=1,
        k_km_update_every=2,
        reuse_q_perm=False,
        max_warm_step_gap=4,
        tail_mode="raw",
        tail_blk=512,
    ),
    "token_fast": SM103TokenConfig(
        name="token_fast",
        backend="fa4_tok",
        fa4_bn=64,
        tok_reduce="lse",
        sparse_steps=(2, 3, 4, 7, 11, 15),
        sparse_layers=_L39_NO0,
        step_layers={2: _L39_NO0, 3: _L40, 4: _L39_NO0, 7: _L39_NO0, 11: _L39_NO0, 15: _L40},
        density=0.076,
        step_densities={2: 0.135, 3: 0.060, 4: 0.076, 7: 0.076, 11: 0.062, 15: 0.045},
        layer_factors=_magi2_layer_factors(_L40, l0_w=4.5, l39_w=3.2, l138_w=1.45),
        subq_mode="pc",
        subq_fp8=True,
        per_proto_lse=True,
        beta_kbias=0.0,
        beta_blk_bias=0.20,
        kkt_mode="bounded_global",
        d_row_min=0.12,
        d_row_min_frac=0.64,
        d_row_max_mult=2.3,
        sp_rank_balance=True,
        k_clusters_q=128,
        k_clusters_k=112,
        km_cold_iters=2,
        km_warm_iters=1,
        km_update_every=2,
        k_km_update_every=3,
        reuse_q_perm=True,
        max_warm_step_gap=4,
        tail_mode="raw",
        tail_blk=512,
    ),
    "token_ultrafast": SM103TokenConfig(
        name="token_ultrafast",
        backend="fa4_tok",
        fa4_bn=64,
        tok_reduce="lse",
        sparse_steps=(1, 2, 3, 4, 7, 11, 15),
        sparse_layers=_L39_NO0,
        step_layers={1: _L39_NO0, 2: _L39_NO0, 3: _L40, 4: _L39_NO0, 7: _L39_NO0, 11: _L39_NO0, 15: _L40},
        density=0.085,
        step_densities={1: 0.16, 2: 0.11, 3: 0.065, 4: 0.085, 7: 0.085, 11: 0.070, 15: 0.050},
        layer_factors=_magi2_layer_factors(_L40, l0_w=4.5, l39_w=3.2, l138_w=1.45),
        subq_mode="pc",
        subq_fp8=True,
        per_proto_lse=True,
        beta_kbias=0.0,
        beta_blk_bias=0.20,
        kkt_mode="bounded_global",
        d_row_min=0.12,
        d_row_min_frac=0.62,
        d_row_max_mult=2.4,
        sp_rank_balance=True,
        k_clusters_q=128,
        k_clusters_k=112,
        km_cold_iters=2,
        km_warm_iters=1,
        km_update_every=2,
        k_km_update_every=3,
        reuse_q_perm=True,
        max_warm_step_gap=4,
        tail_mode="raw",
        tail_blk=512,
    ),
    "token_gather": SM103TokenConfig(
        name="token_gather",
        backend="gather",
        sparse_steps=(2, 3, 4, 7, 11, 15),
        sparse_layers=_L38_MID,
        density=0.10,
        step_densities={2: 0.15, 3: 0.08, 4: 0.10, 7: 0.10, 11: 0.09, 15: 0.07},
        layer_factors=_u_shape_layers(_L38_MID, 1.20),
        subq_mode="pc",
        subq_fp8=True,
        beta_kbias=0.75,
        tail_mode="trunc_normal",
        d_head_min=0.04,
        d_cap_max=0.50,
    ),
}
PRESETS["token_sm103"] = PRESETS["token_fast"]


def load_config(mode: str) -> SM103TokenConfig:
    env_cfg = os.environ.get("MAGI2_SPARSE_CONFIG", "").strip()
    if env_cfg:
        if os.path.isfile(env_cfg):
            with open(env_cfg, encoding="utf-8") as f:
                return SM103TokenConfig.from_dict(json.load(f))
        return SM103TokenConfig.from_dict(json.loads(env_cfg))
    if mode not in PRESETS:
        raise ValueError(f"Unknown SM103 token preset {mode!r}; choose from {sorted(PRESETS)}")
    return PRESETS[mode]


# ---------------------------------------------------------------------------
# Engine Implementation
# ---------------------------------------------------------------------------

def _full_dense(q: Tensor, kv: Tensor, g: Tensor, sinks: Tensor, perm: Tensor, valid: int) -> Tensor:
    flash_attn_func, _finish = _get_dense_fa4_deps()
    o, l = flash_attn_func(q[None], *kv[None].split((8, 8), 2), return_lse=True, pack_gqa=True)
    y = q.new_empty(len(q), 8192)
    _finish[(len(q), 8)](o, l.contiguous(), sinks, g, perm, y, len(q), valid, o.stride(2), o.stride(1))
    return y


class SM103TokenEngine:
    """Stateful SM103 1-token SparseEngine with preallocated workspaces & cross-step reuse."""

    def __init__(self, cfg: SM103TokenConfig) -> None:
        self.cfg = cfg
        self.layer_state: dict[int, dict[str, Any]] = {}
        self.ws: dict[str, Any] = {}
        self.timings_ms: dict[str, list[float]] = {
            "partition": [],
            "kv_stats": [],
            "kkt_thresh": [],
            "score_unpack": [],
            "tail_tn": [],
            "gather_attn": [],
            "tail_merge": [],
            "suffix_dense": [],
        }

    def clear(self) -> None:
        self.layer_state.clear()
        self.ws.clear()

    def _buf(self, name: str, shape: tuple[int, ...], dt: torch.dtype, dev: torch.device) -> Tensor:
        t = self.ws.get(name)
        if t is None or tuple(t.shape) != shape or t.dtype != dt or t.device != dev:
            t = torch.empty(shape, dtype=dt, device=dev)
            self.ws[name] = t
        return t

    def attend(
        self,
        q: Tensor,      # [Lq_local, 64, 128] BF16
        kv: Tensor,     # [Lk, 16, 128] BF16 (8 K + 8 V)
        g: Tensor,      # [Lq_local, 64] BF16
        sinks: Tensor,  # [64] FP32
        perm: Tensor,   # [Lq_local] int32 (ctx.perm for suffix _finish)
        vq: int,        # number of local video query rows
        V_global: int,  # global video key count
        valid_q: int,   # valid local query rows
        step: int,
        layer: int,
        d_call: float,
    ) -> Tensor:
        cfg = self.cfg
        dev = q.device
        dtype = q.dtype
        Hq = q.shape[1]
        Hkv = kv.shape[1] // 2
        D = q.shape[2]
        gqa = Hq // Hkv
        Lk = kv.shape[0]
        scale = D ** -0.5

        if vq < 4 or not q.is_cuda or triton is None:
            return _full_dense(q, kv, g, sinks, perm, valid_q)

        # Clean invariant: V_blocks = V_global // 128 pure-video 128-key blocks;
        # all remaining keys [V_aligned : Lk) (tail video + all audio + all text) are pinned 100% dense!
        use_fa4 = cfg.backend == "fa4_tok"
        V_blocks = V_global // 128
        V_aligned = V_blocks * 128
        nk_all = (Lk + 127) // 128
        Lk_pad = nk_all * 128
        if use_fa4:
            nq256 = (vq + 255) // 256
            nq = nq256 * 2       # 128-row half-tiles -> 4 fine PC prototypes per 256-row FA4 tile!
            Lpad_q = nq256 * 256
            q_blk_sz = 256
        else:
            nq256 = 0
            nq = (vq + 127) // 128
            Lpad_q = nq * 128
            q_blk_sz = 128

        prof = cfg.profile
        ev = (lambda: torch.cuda.Event(enable_timing=True)) if prof else None
        marks: list[tuple[str, Any, Any]] = []

        def _t0():
            if not prof:
                return None
            e = ev()
            e.record()
            return e

        def _t1(name: str, e0):
            if prof and e0 is not None:
                e1 = ev()
                e1.record()
                marks.append((name, e0, e1))

        # 1. Dual-side Mahalanobis partitioning (Q: 64 heads on local vq; K: 8 heads ONLY on global V_aligned)
        t0 = _t0()
        lst = self.layer_state.setdefault(layer, {})
        st_q = lst.setdefault("q", {})
        st_k = lst.setdefault("k", {})
        q_gap = step - st_q.get("last_step", -999)
        k_gap = step - st_k.get("last_step", -999)
        q_cold = (
            st_q.get("centroids") is None
            or st_q.get("vq") != vq
            or step <= st_q.get("last_step", -1)
            or (cfg.max_warm_step_gap > 0 and q_gap > cfg.max_warm_step_gap)
        )
        k_cold = (
            st_k.get("centroids") is None
            or st_k.get("Va") != V_aligned
            or step <= st_k.get("last_step", -1)
            or (cfg.max_warm_step_gap > 0 and k_gap > cfg.max_warm_step_gap)
        )
        if q_cold:
            st_q.clear()
        if k_cold:
            st_k.clear()

        qv = q[:vq]  # [vq, 64, 128]
        kv_v = kv[:V_aligned, :Hkv, :]  # [V_aligned, 8, 128]
        if cfg.cluster_q or (cfg.cluster_k and V_blocks >= 4):
            cov_aligned_kmeans, fixed_cov = _get_cov_kmeans_deps()

        if cfg.cluster_q:
            q_cnt = st_q.get("count", 0)
            q_do_upd = q_cold or (q_cnt % cfg.km_update_every == 0)
            if cfg.reuse_q_perm and (not q_do_upd) and st_q.get("perm") is not None:
                perm_q = st_q["perm"]
            else:
                if q_do_upd or st_q.get("M") is None:
                    mq = fixed_cov(kv_v[None], stride=16).repeat_interleave(gqa, 0)
                    st_q["M"] = mq
                else:
                    mq = st_q["M"]
                Kq_eff = max(4, min(cfg.k_clusters_q, nq256 if use_fa4 else (vq // 32)))
                if q_cold:
                    sq_lay, cq = cov_aligned_kmeans(
                        qv[None], K=Kq_eff, iters=cfg.km_cold_iters, M=mq,
                        block=q_blk_sz, pin_first=0, init_stride=8, tour=False,
                    )
                else:
                    sq_lay, cq = cov_aligned_kmeans(
                        qv[None], K=Kq_eff, iters=cfg.km_warm_iters, centroids=st_q["centroids"],
                        M=mq, block=q_blk_sz, pin_first=0, init_stride=8,
                        update_centroids=q_do_upd, tour=False,
                        warm_sub_iters=(cfg.km_warm_sub_iters if q_do_upd else 0),
                    )
                perm_q = sq_lay.perm[0].contiguous()  # [64, vq]
                st_q["centroids"] = cq
                st_q["vq"] = vq
                if cfg.reuse_q_perm:
                    st_q["perm"] = perm_q
            st_q["last_step"] = step
            st_q["count"] = q_cnt + 1
        else:
            perm_q = self._buf("ident_q", (Hq, vq), torch.int32, dev)
            if self.ws.get("ident_q_len") != vq:
                perm_q.copy_(torch.arange(vq, dtype=torch.int32, device=dev).unsqueeze(0).expand(Hq, vq))
                self.ws["ident_q_len"] = vq

        if cfg.cluster_k and V_blocks >= 4:
            k_cnt = st_k.get("count", 0)
            k_do_upd = k_cold or (k_cnt % cfg.k_km_update_every == 0)
            if (not k_do_upd) and st_k.get("perm") is not None:
                # Zero-cost cross-step K permutation reuse!
                perm_k = st_k["perm"]
            else:
                if k_do_upd or st_k.get("M") is None:
                    mk = fixed_cov(qv[None], stride=8).reshape(Hkv, gqa, D, D).mean(1)
                    st_k["M"] = mk
                else:
                    mk = st_k["M"]
                Kk_eff = max(16, min(cfg.k_clusters_k, V_blocks // 4))
                if k_cold:
                    sk_lay, ck = cov_aligned_kmeans(
                        kv_v[None], K=Kk_eff, iters=cfg.km_cold_iters, M=mk,
                        block=128, pin_first=0, init_stride=24, tour=False,
                    )
                else:
                    sk_lay, ck = cov_aligned_kmeans(
                        kv_v[None], K=Kk_eff, iters=cfg.km_warm_iters, centroids=st_k["centroids"],
                        M=mk, block=128, pin_first=0, init_stride=24,
                        update_centroids=k_do_upd, tour=False,
                        warm_sub_iters=(cfg.km_warm_sub_iters if k_do_upd else 0),
                    )
                perm_k = sk_lay.perm[0].contiguous()  # [8, V_aligned]
                st_k["centroids"] = ck
                st_k["Va"] = V_aligned
                st_k["perm"] = perm_k
            st_k["last_step"] = step
            st_k["count"] = k_cnt + 1
            has_kperm = True
        else:
            perm_k = self._buf("dummy_kp", (1,), torch.int32, dev)
            has_kperm = False
        _t1("partition", t0)

        # 2. Fused Q prototypes + GQA 8-KV-head permute / centroids / k_var / FP8 K / vbias
        t0 = _t0()
        need_tail = cfg.tail_mode != "none" and V_blocks > 0
        need_tn = cfg.tail_mode == "trunc_normal" and need_tail
        need_bivar = need_tn and cfg.tn_bivar
        has_kb = cfg.beta_kbias > 0.0
        need_vnorm = has_kb and cfg.kkt_cross_head and cfg.kkt_cross_vnorm
        use_fp8 = cfg.subq_fp8
        use_tour = cfg.subq_mode == "tour_half"

        perm_q_pad = self._buf("perm_q_pad", (Hq, Lpad_q), torch.int32, dev)
        qp = self._buf("qp", (Lpad_q, Hq, D), dtype, dev)
        qm = self._buf("qm", (Hq, nq, D), torch.float32, dev)
        qex2 = self._buf("qex2", (Hq, nq, D), torch.float32, dev)
        q2 = self._buf("q2", (Hq, nq, 2, D), dtype, dev)
        q_proto_ex2 = self._buf("q_proto_ex2", (Hq, nq, D), torch.float32, dev) if need_bivar else qex2
        u0 = qm if use_tour else self._buf("u0", (Hq, nq, D), torch.float32, dev)

        if use_fp8:
            q_lo = self._buf("q_lo_fp8", (Hq, nq, D), torch.float8_e4m3fn, dev)
            q_hi = self._buf("q_hi_fp8", (Hq, nq, D), torch.float8_e4m3fn, dev)
            sq_lo = self._buf("sq_lo", (Hq, nq), torch.float32, dev)
            sq_hi = self._buf("sq_hi", (Hq, nq), torch.float32, dev)
        else:
            q_lo = self._buf("q_lo_bf16", (Hq, nq, D), dtype, dev)
            q_hi = self._buf("q_hi_bf16", (Hq, nq, D), dtype, dev)
            sq_lo = qm
            sq_hi = qm

        _q_perm_mean_ex2_sm103_kernel[(nq, Hq)](
            qv, perm_q, perm_q_pad, qp, qm, qex2, u0,
            q_lo, q_hi, sq_lo, sq_hi, q2, q_proto_ex2,
            vq, nq, Hq, scale,
            qv.stride(0), qv.stride(1),
            qp.stride(0), qp.stride(1),
            WRITE_TOUR=use_tour, EMIT_FP8=use_fp8, EMIT_QPEX2=need_bivar,
            SUB=32, D=D, num_warps=4,
        )
        if not use_tour:
            _q_pc_emit_sm103_kernel[(nq, Hq)](
                qp, qm, u0,
                q_lo, q_hi, sq_lo, sq_hi, q2, q_proto_ex2,
                vq, nq, Hq, scale,
                qp.stride(0), qp.stride(1),
                EMIT_FP8=use_fp8, EMIT_QPEX2=need_bivar,
                SUB=32, D=D, num_warps=4,
            )

        if use_fa4:
            kp = self._buf("kp_ml", (Lk, Hkv, D), dtype, dev)
            vp = self._buf("vp_ml", (Lk, Hkv, D), dtype, dev)
            skp_l, skp_h = kp.stride(0), kp.stride(1)
        else:
            kp = self._buf("kp_hm", (Hkv, Lk, D), dtype, dev)
            vp = self._buf("vp_hm", (Hkv, Lk, D), dtype, dev)
            skp_l, skp_h = kp.stride(1), kp.stride(0)
        ek = self._buf("ek_hm", (Hkv, max(1, V_blocks), D), dtype, dev)
        ev_c = self._buf("ev_hm", (Hkv, max(1, V_blocks), D), dtype, dev)
        k_var = self._buf("k_var", (Hkv, max(1, V_blocks), D), torch.float32, dev) if need_tn else qm
        if use_fp8:
            k_fp8 = self._buf("k_fp8", (Hkv, Lk_pad, D), torch.float8_e4m3fn, dev)
            sk_blk = self._buf("sk_blk", (Hkv, nk_all), torch.float32, dev)
        else:
            k_fp8 = kp
            sk_blk = qm
        if has_kb:
            k_bias = self._buf("k_bias", (Hkv, Lk_pad), torch.float32, dev)
            vb_sum = self._buf("vb_sum", (Hkv,), torch.float32, dev)
            vb_sum.zero_()
            if need_vnorm:
                vn_sum = self._buf("vn_sum", (Hkv,), torch.float32, dev)
                vn_sum.zero_()
            else:
                vn_sum = vb_sum
        else:
            k_bias = qm
            vb_sum = qm
            vn_sum = qm

        _kv_perm_stats_gqa_sm103_kernel[(nk_all, Hkv)](
            kv, perm_k, kp, vp,
            ek, ev_c, k_var,
            k_fp8, sk_blk,
            k_bias, vb_sum, vn_sum,
            Lk, Lk_pad, V_blocks, nk_all, Hkv,
            kv.stride(0), kv.stride(1),
            skp_l, skp_h,
            SUB=32, D=D,
            HAS_PERM=has_kperm, COMPUTE_VAR=need_tn,
            EMIT_FP8=use_fp8, COMPUTE_VBIAS=has_kb, COMPUTE_VNORM=need_vnorm,
            num_warps=4,
        )
        if has_kb:
            _center_vbias_gqa_kernel[(triton.cdiv(Lk_pad, 256), Hkv)](
                k_bias, vb_sum, Lk, Lk_pad, float(cfg.beta_kbias), BLOCK=256, num_warps=4,
            )
        _t1("kv_stats", t0)

        y = q.new_empty((len(q), Hq * D))

        if use_fa4:
            # --- Fast Blackwell 2-CTA FA4 Token-Scored Fine-Block Path (BN in {64, 128, 32}) ---
            fa4_bn = int(cfg.fa4_bn)
            r_bn = 128 // fa4_bn
            V_bn = V_blocks * r_bn

            # 3. SM103 FP8/BF16 Token-Level -> Fine-Block Scoring (with fast per-prototype centroid LSE calibration!)
            t0 = _t0()
            plse0 = plse1 = None
            if cfg.per_proto_lse and V_blocks > 0:
                # Calibrate each of the 2*nq128 Sub-Q prototypes by its centroid LSE (~0.25 ms using 8x coarse centroids!)
                r_lse = 8 if V_blocks >= 32 else (4 if V_blocks >= 16 else 1)
                if r_lse > 1:
                    n_lse_full = (V_blocks // r_lse) * r_lse
                    ek_lse = ek[:, :n_lse_full, :].view(Hkv, n_lse_full // r_lse, r_lse, D).float().mean(2).to(dtype)
                    if n_lse_full < V_blocks:
                        ek_lse = torch.cat([ek_lse, ek[:, n_lse_full:V_blocks, :].float().mean(1, keepdim=True).to(dtype)], dim=1)
                    ek_lse = ek_lse.contiguous()
                else:
                    ek_lse = ek[:, :V_blocks, :]
                n_lse = ek_lse.shape[1]
                s2_c = torch.bmm(
                    (q2.view(Hkv, gqa * nq * 2, D) * scale).to(dtype),
                    ek_lse.transpose(1, 2),
                ).view(Hq, nq, 2, n_lse)
                lse_2p = torch.logsumexp(s2_c.float(), dim=-1)  # [Hq, nq, 2]
                plse0 = lse_2p[:, :, 0].contiguous()
                plse1 = lse_2p[:, :, 1].contiguous()
            sc_buf = self._buf("fa4_sc_blk", (Hq, nq256, V_bn), torch.bfloat16, dev)
            k_for_score = k_fp8 if use_fp8 else kp.transpose(0, 1).contiguous()
            sc_blk = score_tok_to_blk_sm103(
                q_lo, q_hi, k_for_score, scale,
                V_blocks=V_blocks, nk_all_128=nk_all, bn=fa4_bn,
                sq_lo=(sq_lo if use_fp8 else None),
                sq_hi=(sq_hi if use_fp8 else None),
                sk_blk=(sk_blk if use_fp8 else None),
                lse0=plse0,
                lse1=plse1,
                k_bias=(k_bias if has_kb else None),
                reduce_mode=cfg.tok_reduce,
                merge_256=True,
                bm=cfg.select_bm,
                k_blks_per_cta=cfg.select_k_blks_per_cta,
                sc_buf=sc_buf,
            )
            _t1("score_unpack", t0)

            # 4. Zero-Sync Bounded Global KKT Fine-Block Selection + 1-Warp CUDA Pack + 128-Key Residual Bias
            t0 = _t0()
            blk_bias = None
            if cfg.beta_blk_bias > 0.0 and V_blocks > 0:
                vf = ev_c[:, :V_blocks, :].float()  # [Hkv, V_blocks, D]
                bb = 0.75 * (vf - vf.mean(1, keepdim=True)).norm(dim=-1).clamp_min(1e-6).log()
                bb = bb - bb.mean(1, keepdim=True) + vf.square().sum(2).mean(1, keepdim=True).clamp_min(1e-8).log() * 0.5
                blk_bias = (float(cfg.beta_blk_bias) * bb).contiguous()
            cnt_fa4, idx_fa4, eb_video = kkt_pack_fa4_blocks_sm103(
                sc_blk, d_call,
                Lk=Lk, bn=fa4_bn,
                kkt_mode=cfg.kkt_mode,
                blk_bias=blk_bias,
                d_row_min=cfg.d_row_min,
                d_row_min_frac=cfg.d_row_min_frac,
                d_row_max_mult=cfg.d_row_max_mult,
                cross_head=cfg.kkt_cross_head,
                d_head_min=cfg.d_head_min,
                d_cap_max=cfg.d_cap_max,
                gqa=gqa,
                vbias_sum=(vb_sum if need_vnorm else None),
                vnorm_sum=(vn_sum if need_vnorm else None),
                emit_eb=need_tail,
                alpha=cfg.tail_alpha,
                ws=self.ws,
            )
            _t1("kkt_thresh", t0)

            # 5. Tail Centroid Coarsening (128 / 256 / 512 keys per centroid) + Optional Bivariate TN Bias
            t0 = _t0()
            ek_tail = ek[:, :V_blocks, :]
            ev_tail = ev_c[:, :V_blocks, :]
            eb_tail = eb_video
            if need_tail and eb_video is not None:
                r_tail = max(1, int(cfg.tail_blk) // 128)
                if r_tail > 1 and V_blocks >= r_tail:
                    # Merge r_tail adjacent 128-key blocks (same Mahalanobis K-cluster!) with exact logsumexp mass
                    n_full = (V_blocks // r_tail) * r_tail
                    n_groups = n_full // r_tail
                    rem_b = V_blocks - n_full
                    ek_p = ek[:, :n_full, :].view(Hkv, n_groups, r_tail, D).float()
                    ev_p = ev_c[:, :n_full, :].view(Hkv, n_groups, r_tail, D).float()
                    ek_m = ek_p.mean(dim=2).to(dtype)
                    ev_m = ev_p.mean(dim=2).to(dtype)
                    eb_m = torch.logsumexp(eb_video[:, :, :n_full].view(Hq, nq256, n_groups, r_tail), dim=-1)
                    if rem_b > 0:
                        ek_r = ek[:, n_full:V_blocks, :].float().mean(dim=1, keepdim=True).to(dtype)
                        ev_r = ev_c[:, n_full:V_blocks, :].float().mean(dim=1, keepdim=True).to(dtype)
                        eb_r = torch.logsumexp(eb_video[:, :, n_full:V_blocks], dim=-1, keepdim=True)
                        ek_tail = torch.cat([ek_m, ek_r], dim=1).contiguous()
                        ev_tail = torch.cat([ev_m, ev_r], dim=1).contiguous()
                        eb_tail = torch.cat([eb_m, eb_r], dim=2).contiguous()
                    else:
                        ek_tail, ev_tail, eb_tail = ek_m.contiguous(), ev_m.contiguous(), eb_m.contiguous()
                    n_tail = ek_tail.shape[1]
                    if need_tn:
                        kv_p = k_var[:, :n_full, :].view(Hkv, n_groups, r_tail, D)
                        kvar_m = kv_p.mean(dim=2) + (ek_p - ek_m.float().unsqueeze(2)).square().mean(dim=2)
                        if rem_b > 0:
                            ek_rf = ek[:, n_full:V_blocks, :].float()
                            kvar_r = k_var[:, n_full:V_blocks, :].mean(dim=1, keepdim=True) + (
                                ek_rf - ek_rf.mean(dim=1, keepdim=True)
                            ).square().mean(dim=1, keepdim=True)
                            kvar_tail = torch.cat([kvar_m, kvar_r], dim=1).contiguous()
                        else:
                            kvar_tail = kvar_m.contiguous()
                        blk_key = f"blk_sz_{int(cfg.tail_blk)}"
                        blk_sz = self.ws.get(blk_key)
                        if blk_sz is None or blk_sz.shape != (n_tail,) or blk_sz.device != dev:
                            blk_sz = torch.full((n_tail,), r_tail * 128, dtype=torch.int32, device=dev)
                            if rem_b > 0:
                                blk_sz[-1] = rem_b * 128
                            self.ws[blk_key] = blk_sz
                        qex2_256 = qex2.view(Hq, nq256, 2, D).mean(2).contiguous()
                        qpex2_256 = q_proto_ex2.view(Hq, nq256, 2, D).mean(2).contiguous() if need_bivar else None
                        j_buf = self._buf("tn_j_coarse", (Hq, nq256, n_tail), torch.float32, dev)
                        jp_buf = self._buf("tn_jp_coarse", (Hq, nq256, n_tail), torch.float32, dev) if need_bivar else None
                        bivar_tn_bias_sm103_(
                            eb_tail, qex2_256, kvar_tail, blk_sz, scale,
                            alpha=cfg.tail_alpha, tn_c_sig=cfg.tn_c_sig,
                            q_proto_ex2=qpex2_256,
                            tn_rho=cfg.tn_rho, sig2_cap=cfg.tn_sig2_cap, j_buf=j_buf, jp_buf=jp_buf,
                        )
                elif need_tn:
                    blk_sz = self.ws.get("blk_sz_128")
                    if blk_sz is None or blk_sz.shape != (V_blocks,) or blk_sz.device != dev:
                        blk_sz = torch.full((V_blocks,), 128, dtype=torch.int32, device=dev)
                        self.ws["blk_sz_128"] = blk_sz
                    qex2_256 = qex2.view(Hq, nq256, 2, D).mean(2).contiguous()
                    qpex2_256 = q_proto_ex2.view(Hq, nq256, 2, D).mean(2).contiguous() if need_bivar else None
                    j_buf = self._buf("tn_j_256", (Hq, nq256, V_blocks), torch.float32, dev)
                    jp_buf = self._buf("tn_jp_256", (Hq, nq256, V_blocks), torch.float32, dev) if need_bivar else None
                    bivar_tn_bias_sm103_(
                        eb_tail, qex2_256, k_var[:, :V_blocks, :], blk_sz, scale,
                        alpha=cfg.tail_alpha, tn_c_sig=cfg.tn_c_sig,
                        q_proto_ex2=qpex2_256,
                        tn_rho=cfg.tn_rho, sig2_cap=cfg.tn_sig2_cap, j_buf=j_buf, jp_buf=jp_buf,
                    )
            _t1("tail_tn", t0)

            # 6. Blackwell 2-CTA FA4 BlockSparse Attention
            t0 = _t0()
            o_fa4, l_fa4 = fa4_block_sparse_attend(qp, kp, vp, cnt_fa4, idx_fa4, bn=fa4_bn)
            _t1("gather_attn", t0)

            # 7. Fast exp2 Fused Tail Merge + Learnable Sinks + Gate + Scatter
            t0 = _t0()
            merge_tail_sm103(
                qp,
                ek_tail if need_tail else None,
                ev_tail if need_tail else None,
                eb_tail if need_tail else None,
                o_fa4, l_fa4, y[:vq], sinks, g, perm_q_pad, scale,
                bm=cfg.merge_bm, bn=cfg.merge_bn,
                num_warps=cfg.merge_warps, num_stages=cfg.merge_stages,
            )
            _t1("tail_merge", t0)
        else:
            # --- Pure 1-Token Discrete Gather-KV Path ---
            # 3. Sampled KKT Global / Floored Cross-Head Thresholding (zero host sync!)
            t0 = _t0()
            Lsub = min(cfg.thresh_samples, Lk)
            samp_idx = self.ws.get("samp_idx")
            if samp_idx is None or samp_idx.shape != (Lsub,) or self.ws.get("samp_lk") != Lk or samp_idx.device != dev:
                samp_idx = torch.linspace(0, Lk - 1, Lsub, device=dev).round().to(torch.int32).contiguous()
                self.ws["samp_idx"] = samp_idx
                self.ws["samp_lk"] = Lk

            k_sub = self._buf("k_sub", (Hkv, Lsub, D), dtype, dev)
            kb_sub = self._buf("kb_sub", (Hkv, Lsub), torch.float32, dev) if has_kb else qm
            _k_sub_gather_gqa_kernel[(Lsub, Hkv)](
                kp, k_bias, samp_idx, k_sub, kb_sub,
                Lk, Lk_pad, Lsub, HAS_KB=has_kb, D=D, num_warps=4,
            )
            # Native GQA bmm: [Hkv, gqa*nq*2, D] @ [Hkv, D, Lsub] -> [Hq, nq, 2, Lsub]
            s2_sub = torch.bmm(
                q2.view(Hkv, gqa * nq * 2, D),
                k_sub.transpose(1, 2),
            ).view(Hq, nq, 2, Lsub)
            sc_bf16 = self._buf("sc_bf16", (Hq, nq, Lsub), torch.bfloat16, dev)
            lse0 = self._buf("lse0", (Hq, nq), torch.float32, dev)
            lse_delta = self._buf("lse_delta", (Hq, nq), torch.float32, dev)
            _subq2_lse_gqa_bf16_kernel[(Hq * nq,)](
                s2_sub, kb_sub, sc_bf16, lse0, lse_delta,
                nq, Lsub, scale, gqa=gqa, HAS_KB=has_kb,
                BL=triton.next_power_of_2(Lsub), num_warps=4,
            )

            # Account for pinned suffix [V_aligned : Lk) when targeting d_call
            suffix_frac = (Lk - V_aligned) / max(1, Lk)
            d_target = max(0.02, min(0.95, d_call - suffix_frac * 0.5))
            thresh_norm = kkt_threshold_sm103(
                sc_bf16, d_target,
                cross_head=cfg.kkt_cross_head,
                d_head_min=cfg.d_head_min,
                d_cap_max=cfg.d_cap_max,
                gqa=gqa,
                vbias_sum=(vb_sum if need_vnorm else None),
                vnorm_sum=(vn_sum if need_vnorm else None),
                Lk=Lk,
                ws=self.ws,
            )
            thresh = (thresh_norm + lse0).contiguous()
            _t1("kkt_thresh", t0)

            # 4. SM103 Accelerated Token-Level Scoring + Bitmask Unpack
            t0 = _t0()
            d_cap_eff = max(cfg.d_cap_max, min(0.98, d_call + 0.12))
            max_tok = min(Lk, max(256, int(math.ceil(Lk * d_cap_eff))))
            n_words = (Lk + 31) // 32
            bits_buf = self._buf("bits_u32", (Hq, nq, n_words), torch.uint32, dev)
            idx_buf = self._buf("tok_idx", (Hq, nq, max_tok), torch.int32, dev)
            cnt_buf = self._buf("tok_cnt", (Hq, nq), torch.int32, dev)
            eb_buf = self._buf("eb_all", (Hq, nq, nk_all), torch.float32, dev) if need_tail else None

            tok_idx, tok_cnt, eb_all = score_subq_bitmask_sm103(
                q_lo, q_hi,
                k_fp8 if use_fp8 else kp,
                thresh, scale,
                lse_delta=lse_delta,
                k_bias=(k_bias if has_kb else None),
                sq_lo=(sq_lo if use_fp8 else None),
                sq_hi=(sq_hi if use_fp8 else None),
                sk_blk=(sk_blk if use_fp8 else None),
                Lk=Lk,
                pin_first_k=0,
                pin_tail_start=V_aligned,
                max_tok=max_tok,
                emit_bias=need_tail,
                alpha=cfg.tail_alpha,
                pad_tail=False,
                bm=cfg.select_bm,
                k_blks_per_cta=cfg.select_k_blks_per_cta,
                bits_buf=bits_buf,
                idx_buf=idx_buf,
                cnt_buf=cnt_buf,
                eb_buf=eb_buf,
                fixup_truncated=False,
            )
            _t1("score_unpack", t0)

            # 5. Bivariate Truncated-Normal MGF Tail Bias Compensation (pure video blocks 0..V_blocks-1)
            t0 = _t0()
            eb_video = None
            if need_tail and eb_all is not None:
                eb_video = eb_all[:, :, :V_blocks].contiguous()
                if need_tn:
                    blk_sz = self.ws.get("blk_sz_128")
                    if blk_sz is None or blk_sz.shape != (V_blocks,) or blk_sz.device != dev:
                        blk_sz = torch.full((V_blocks,), 128, dtype=torch.int32, device=dev)
                        self.ws["blk_sz_128"] = blk_sz
                    j_buf = self._buf("tn_j", (Hq, nq, V_blocks), torch.float32, dev)
                    jp_buf = self._buf("tn_jp", (Hq, nq, V_blocks), torch.float32, dev) if need_bivar else None
                    bivar_tn_bias_sm103_(
                        eb_video, qex2, k_var[:, :V_blocks, :], blk_sz, scale,
                        alpha=cfg.tail_alpha, tn_c_sig=cfg.tn_c_sig,
                        q_proto_ex2=(q_proto_ex2 if need_bivar else None),
                        tn_rho=cfg.tn_rho, j_buf=j_buf, jp_buf=jp_buf,
                    )
            _t1("tail_tn", t0)

            # 6. Single-Launch SM103 1-Token Gather-KV + Extra-Centroids + Sinks + Gate + Scatter!
            t0 = _t0()
            gather_kv_extra_sm103(
                qp, kp, vp, tok_idx, tok_cnt, scale,
                extra_k=(ek[:, :V_blocks, :] if need_tail else None),
                extra_v=(ev_c[:, :V_blocks, :] if need_tail else None),
                extra_bias=eb_video,
                sinks=sinks,
                gate=g,
                out_perm=perm_q_pad,
                out_len=vq,
                out_buf=y[:vq].view(vq, Hq, D),
                head_lpt=cfg.head_lpt,
                bn=cfg.gather_bn,
                bn_extra=cfg.gather_bn_extra,
                num_warps=cfg.gather_warps,
                num_stages=cfg.gather_stages,
            )
            _t1("gather_attn", t0)

        # 8. Exact dense FA4 on non-video suffix queries (Audio + Text rows vq..len(q))
        t0 = _t0()
        if vq < len(q):
            y[vq:] = _full_dense(q[vq:], kv, g[vq:], sinks, perm[vq:] - vq, valid_q - vq)
        _t1("suffix_dense", t0)

        if prof and marks:
            torch.cuda.synchronize(dev)
            for name, e0, e1 in marks:
                self.timings_ms[name].append(float(e0.elapsed_time(e1)))
        return y


# ---------------------------------------------------------------------------
# Overlay Context Manager for AGY-Hybrid-ShardedKV (S8) & Standalone Dense
# ---------------------------------------------------------------------------

@contextmanager
def sm103_token_overlay(model, seq, cfg: SM103TokenConfig, record: dict[str, Any], *, front: int = 0):
    """Attach SM103 1-token SparseEngine onto ``ShardedPackedKV`` (S8) or standalone dense attention."""
    table = cfg.build_table()
    if not table:
        yield
        return

    engine = SM103TokenEngine(cfg)
    kv = model.block.layers[front].kv
    original = kv.attend
    if getattr(original, "_sm103_token_wrapped", False):
        raise RuntimeError("sm103_token_overlay is already active on this model")
    prev_sparse_keys = getattr(kv, "sparse_keys", None)
    if prev_sparse_keys is not None:
        kv.sparse_keys = set(table.keys())

    seen: list[tuple[int, int]] = []
    dense_fb = 0

    def attention(q, data, g, ctx, sinks):
        nonlocal dense_fb
        key = (kv._current, kv._seen + front)
        if key not in table:
            return original(q, data, g, ctx, sinks)
        assert not kv._reuse and ctx.valid == seq.valid and len(q) * kv.world == seq.total
        vq = max(0, min(len(q), seq.V - kv.rank * len(q)))
        if vq < 4:
            dense_fb += 1
            seen.append(key)
            return original(q, data, g, ctx, sinks)
        valid_q = min(len(q), seq.valid - kv.rank * len(q))
        d = table[key]
        if cfg.sp_rank_balance and seq.V < seq.valid:
            preceding = (seq.V - 1) // len(q)
            vi = seq.V - preceding * len(q)
            rest = seq.valid - seq.V
            if vi > 0 and preceding > 0:
                last = max(0.055, (d * (rest + vi) - rest) / vi)
                d = last if kv.rank == preceding else (d * seq.valid - last * vi - rest) / (preceding * len(q))
                d = max(0.055, min(1.0, d))
        out = engine.attend(q, data, g, sinks, ctx.perm, vq, seq.V, valid_q, key[0], key[1], d)
        seen.append(key)
        return out

    attention._sm103_token_wrapped = True
    kv.attend = attention
    try:
        yield engine
        record.update(
            mode=cfg.name,
            visits=len(seen),
            calls=len(seen) - dense_fb,
            sparse_calls=len(seen) - dense_fb,
            local_fallbacks=dense_fb,
            mean_d=(sum(table.values()) / len(table)) if table else 0.0,
            min_d=min(table.values()) if table else 0.0,
            max_d=max(table.values()) if table else 0.0,
        )
    finally:
        del kv.attend
        if prev_sparse_keys is not None:
            kv.sparse_keys = prev_sparse_keys
        engine.clear()
