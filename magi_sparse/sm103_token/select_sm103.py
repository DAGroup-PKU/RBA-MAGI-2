"""SM103 (Blackwell B300) accelerated token-level selection kernels for MAGI-2.

Implements:
1. ``score_subq_bitmask_sm103``: Native 8:1 GQA M-grouped zero-materialization 2-prototype Sub-Q
   scoring + value-residual bias + threshold + prefix/suffix pinning + in-register bitpacking
   (uint32) + block-128 residual-count extra_bias in a single Blackwell tcgen05 Triton kernel
   (supports both pure BF16 and score-only FP8 E4M3).
2. ``unpack_bits_sm103``: Ultra-fast 1-warp-per-row CUDA C++ bitmask unpacker using 128-bit
   ``uint4`` coalesced loads + ``__popc`` + ``__shfl_up_sync`` warp prefix scan + ``__ffs``
   bit extraction (with automatic Triton fallback).
3. ``kkt_threshold_sm103``: Zero-sync sampled 2-pass BF16 radix histogram + 24-iter floored
   cross-head KKT GPU bisection (zero ``.item()`` host syncs).
4. ``reference_select_tokens_subq``: Exact PyTorch FP32 reference for unit parity verification.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


# ---------------------------------------------------------------------------
# Fast CUDA C++ 1-warp-per-row uint4 bitmask unpacker (SM90 / SM100 / SM103)
# ---------------------------------------------------------------------------

_CUDA_UNPACK_MOD = None
_CUDA_UNPACK_TRIED = False

_CUDA_UNPACK_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__global__ void unpack_u32_warp_kernel(
    const uint32_t* __restrict__ bits,   // [R, n_words]
    int32_t* __restrict__ out_idx,       // [R, max_tok]
    int32_t* __restrict__ out_cnt,       // [R]
    int32_t* __restrict__ trunc_flag,    // [1] optional (nullptr if unused)
    int64_t R,
    int32_t n_words,
    int32_t Lk,
    int32_t max_tok,
    int32_t pad_tail
) {
    // 4 warps per CTA (128 threads), 1 warp per row
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * 4 + warp_in_cta;
    if (row >= R) return;

    const uint32_t* row_bits = bits + row * (int64_t)n_words;
    int32_t* row_out = out_idx + row * (int64_t)max_tok;

    int32_t running = 0;
    bool hit_cap = false;

    // Vectorized path: each lane handles 4 uint32 words (128 keys) -> 4096 keys/warp-iter
    const int32_t n_vec = n_words >> 2;
    const int32_t vec_words = n_vec << 2;
    const uint4* row_vec = reinterpret_cast<const uint4*>(row_bits);
    const bool aligned16 = (((uintptr_t)row_bits) & 15) == 0;

    for (int32_t base_v = 0; base_v < n_vec; base_v += 32) {
        const int32_t vi = base_v + lane;
        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        if (vi < n_vec) {
            if (aligned16) {
                uint4 v = row_vec[vi];
                w0 = v.x; w1 = v.y; w2 = v.z; w3 = v.w;
            } else {
                const int32_t wbase = vi << 2;
                w0 = row_bits[wbase + 0];
                w1 = row_bits[wbase + 1];
                w2 = row_bits[wbase + 2];
                w3 = row_bits[wbase + 3];
            }
        }
        int32_t c = __popc(w0) + __popc(w1) + __popc(w2) + __popc(w3);

        // Warp inclusive prefix sum
        int32_t scan = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += up;
        }
        int32_t warp_tot = __shfl_sync(0xffffffffu, scan, 31);
        int32_t pos = running + (scan - c);

        if (c > 0 && pos < max_tok) {
            const int32_t key_base = vi * 128;
            uint32_t ws[4] = {w0, w1, w2, w3};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t w = ws[k];
                const int32_t kb = key_base + (k << 5);
                while (w && pos < max_tok) {
                    int bit = __ffs(w) - 1;
                    int32_t kid = kb + bit;
                    if (kid < Lk) {
                        row_out[pos++] = kid;
                    }
                    w &= (w - 1);
                }
            }
        }
        running += warp_tot;
        if (running >= max_tok) {
            if (running > max_tok) hit_cap = true;
            running = max_tok;
            break;
        }
    }

    // Remainder words (< 4 words) if we haven't hit max_tok
    if (running < max_tok && vec_words < n_words) {
        const int32_t wi = vec_words + lane;
        uint32_t w = (wi < n_words) ? row_bits[wi] : 0u;
        int32_t c = __popc(w);
        int32_t scan = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += up;
        }
        int32_t warp_tot = __shfl_sync(0xffffffffu, scan, 31);
        int32_t pos = running + (scan - c);
        if (c > 0 && pos < max_tok) {
            const int32_t kb = wi << 5;
            while (w && pos < max_tok) {
                int bit = __ffs(w) - 1;
                int32_t kid = kb + bit;
                if (kid < Lk) {
                    row_out[pos++] = kid;
                }
                w &= (w - 1);
            }
        }
        running += warp_tot;
        if (running > max_tok) {
            hit_cap = true;
            running = max_tok;
        }
    }

    if (lane == 0) {
        out_cnt[row] = running;
        if (hit_cap && trunc_flag != nullptr) {
            atomicExch(trunc_flag, 1);
        }
    }
    if (pad_tail && running < max_tok) {
        for (int32_t p = running + lane; p < max_tok; p += 32) {
            row_out[p] = -1;
        }
    }
}

void launch_unpack_u32_warp(
    torch::Tensor bits,
    torch::Tensor out_idx,
    torch::Tensor out_cnt,
    torch::Tensor trunc_flag,
    int64_t Lk,
    int64_t pad_tail
) {
    const int64_t R = bits.size(0);
    const int32_t n_words = (int32_t)bits.size(1);
    const int32_t max_tok = (int32_t)out_idx.size(1);
    if (R <= 0 || max_tok <= 0) return;
    const int64_t grid = (R + 3) / 4;
    auto stream = at::cuda::getCurrentCUDAStream();
    int32_t* tf_ptr = (trunc_flag.numel() > 0) ? trunc_flag.data_ptr<int32_t>() : nullptr;
    unpack_u32_warp_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(bits.data_ptr()),
        out_idx.data_ptr<int32_t>(),
        out_cnt.data_ptr<int32_t>(),
        tf_ptr,
        R,
        n_words,
        (int32_t)Lk,
        max_tok,
        (int32_t)pad_tail
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("unpack_u32_warp", &launch_unpack_u32_warp, "1-warp-per-row uint4 bitmask unpack");
}
"""


def _get_cuda_unpack():
    global _CUDA_UNPACK_MOD, _CUDA_UNPACK_TRIED
    if _CUDA_UNPACK_TRIED:
        return _CUDA_UNPACK_MOD
    _CUDA_UNPACK_TRIED = True
    if not torch.cuda.is_available() or os.environ.get("MAGI2_DISABLE_CUDA_UNPACK") == "1":
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        import torch.distributed as dist
        is_dist = dist.is_available() and dist.is_initialized()
        if is_dist and dist.get_rank() != 0:
            dist.barrier()
        build_dir = os.path.join(
            os.environ.get("TRITON_CACHE_DIR", "/tmp"),
            f"sm103_unpack_ext_u{os.getuid()}",
        )
        os.makedirs(build_dir, exist_ok=True)
        _CUDA_UNPACK_MOD = load_inline(
            name="sm103_unpack_u32_ext",
            cpp_sources="",
            cuda_sources=_CUDA_UNPACK_SRC,
            functions=None,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            build_directory=build_dir,
            verbose=False,
        )
        if is_dist and dist.get_rank() == 0:
            dist.barrier()
    except Exception:
        _CUDA_UNPACK_MOD = None
    return _CUDA_UNPACK_MOD


# ---------------------------------------------------------------------------
# Triton Kernels (Blackwell SM103 tcgen05 Tensor Cores)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _score_subq_bitmask_sm103_kernel(
        QLO_ptr, QHI_ptr, SQLO_ptr, SQHI_ptr,
        K_ptr, SK_ptr, KB_ptr,
        TH_ptr, DLSE_ptr,
        BITS_ptr, CNT_ptr, EB_ptr,
        M_grp, nq, Lk, nk, n_words,
        gqa: tl.constexpr,
        sq_h, sq_m,
        sk_h, sk_l,
        pin_first_k, pin_tail_start, log_alpha,
        K_BLKS_PER_CTA: tl.constexpr,
        BM: tl.constexpr,
        D: tl.constexpr,
        USE_FP8: tl.constexpr,
        HAS_LSE_DELTA: tl.constexpr,
        HAS_KBIAS: tl.constexpr,
        EMIT_BIAS: tl.constexpr,
        EMIT_CNT: tl.constexpr,
    ):
        """Native GQA M-grouped 2-prototype Sub-Q token-level scoring -> uint32 bitmask + residual bias.

        Layout:
          - QLO, QHI: [Hkv, gqa * nq, D] (contiguous along D; BF16 pre-scaled by scale, or FP8 E4M3).
          - SQLO, SQHI (when USE_FP8): [Hkv, gqa * nq] fp32 (pre-multiplied by scale).
          - K: [Hkv, Lk_pad, D] (BF16 or FP8 E4M3; when BF16 can be strided [Lk, Hkv, D] via sk_l/sk_h).
          - SK (when USE_FP8): [Hkv, nk] fp32 per-128-block K scale.
          - KB (when HAS_KBIAS): [Hkv, Lk_pad] fp32 value-residual bias (shared across GQA group!).
          - TH, DLSE: [Hkv, gqa * nq] fp32.
          - BITS: [Hkv * gqa * nq, n_words] uint32.
          - EB: [Hkv * gqa * nq, nk] fp32.
        """
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        hk = tl.program_id(2).to(tl.int64)

        rm = pid_m * BM + tl.arange(0, BM)
        m_ok = rm < M_grp
        rm64 = rm.to(tl.int64)
        rd = tl.arange(0, D)

        # Load Q_lo and Q_hi tiles [BM, D] once per CTA (reused across all K_BLKS_PER_CTA key blocks!)
        q_off = hk * sq_h + rm64[:, None] * sq_m + rd[None, :]
        if USE_FP8:
            z_q = tl.zeros([BM, D], dtype=tl.float8e4nv)
            qlo = tl.load(QLO_ptr + q_off, mask=m_ok[:, None], other=z_q)
            qhi = tl.load(QHI_ptr + q_off, mask=m_ok[:, None], other=z_q)
            sq0 = tl.load(SQLO_ptr + hk * M_grp + rm64, mask=m_ok, other=0.0).to(tl.float32)
            sq1 = tl.load(SQHI_ptr + hk * M_grp + rm64, mask=m_ok, other=0.0).to(tl.float32)
        else:
            qlo = tl.load(QLO_ptr + q_off, mask=m_ok[:, None], other=0.0)
            qhi = tl.load(QHI_ptr + q_off, mask=m_ok[:, None], other=0.0)
            sq0 = tl.zeros([BM], dtype=tl.float32)
            sq1 = tl.zeros([BM], dtype=tl.float32)

        row_global = hk * M_grp + rm64
        th = tl.load(TH_ptr + row_global, mask=m_ok, other=1e30).to(tl.float32)
        if HAS_LSE_DELTA:
            dlse = tl.load(DLSE_ptr + row_global, mask=m_ok, other=0.0).to(tl.float32)
        else:
            dlse = tl.zeros([BM], dtype=tl.float32)

        blk0 = pid_k * K_BLKS_PER_CTA
        blk1 = tl.minimum(blk0 + K_BLKS_PER_CTA, nk)

        col = tl.arange(0, 128)
        bit_pos = (1 << tl.arange(0, 32)).to(tl.uint32)
        w_idx = tl.arange(0, 4)
        cta_cnt = tl.zeros([BM], dtype=tl.int32)

        for blk in range(blk0, blk1):
            k_base = blk * 128
            k_ids = k_base + col
            k_ok = k_ids < Lk
            k_off = hk * sk_h + k_ids[:, None].to(tl.int64) * sk_l + rd[None, :]
            if USE_FP8:
                z_k = tl.zeros([128, D], dtype=tl.float8e4nv)
                kt = tl.load(K_ptr + k_off, mask=k_ok[:, None], other=z_k)
                sk_val = tl.load(SK_ptr + hk * nk + blk).to(tl.float32)
                s0 = tl.dot(qlo, tl.trans(kt), out_dtype=tl.float32) * (sq0[:, None] * sk_val)
                s1 = tl.dot(qhi, tl.trans(kt), out_dtype=tl.float32) * (sq1[:, None] * sk_val)
            else:
                kt = tl.load(K_ptr + k_off, mask=k_ok[:, None], other=0.0)
                s0 = tl.dot(qlo, tl.trans(kt), out_dtype=tl.float32)
                s1 = tl.dot(qhi, tl.trans(kt), out_dtype=tl.float32)

            if HAS_LSE_DELTA:
                s1 = s1 + dlse[:, None]

            diff = tl.abs(s0 - s1)
            t = tl.maximum(1.0 - 0.34 * diff, 0.0)
            sc = tl.maximum(s0, s1) + 0.69314718 * (t * t)
            if HAS_KBIAS:
                kb = tl.load(KB_ptr + hk * (nk * 128) + k_ids.to(tl.int64), mask=k_ok, other=0.0).to(tl.float32)
                sc = sc + kb[None, :]

            pin = (k_ids < pin_first_k) | (k_ids >= pin_tail_start)
            keep = k_ok[None, :] & ((sc >= th[:, None]) | pin[None, :])
            keep_u32 = keep.to(tl.uint32)

            # In-register bitpack [BM, 128] -> [BM, 4] uint32 (zero atomics, coalesced 16B stores!)
            words = tl.sum(tl.reshape(keep_u32, [BM, 4, 32]) * bit_pos[None, None, :], axis=2)
            w_cols = blk * 4 + w_idx
            tl.store(
                BITS_ptr + row_global[:, None] * n_words + w_cols[None, :].to(tl.int64),
                words,
                mask=m_ok[:, None] & (w_cols[None, :] < n_words),
            )

            sel_cnt = tl.sum(keep_u32, axis=1).to(tl.int32)
            if EMIT_CNT:
                cta_cnt += sel_cnt
            if EMIT_BIAS:
                blk_sz = tl.minimum(128, Lk - k_base)
                rem = tl.maximum(blk_sz - sel_cnt, 0)
                eb = tl.where(rem > 0, tl.log(tl.maximum(rem, 1).to(tl.float32)) + log_alpha, float("-inf"))
                tl.store(EB_ptr + row_global * nk + blk, eb, mask=m_ok)

        if EMIT_CNT:
            tl.atomic_add(CNT_ptr + row_global, cta_cnt, mask=m_ok)

    @triton.jit
    def _fixup_truncated_bias_sm103_kernel(
        IDX_ptr, CNT_ptr, EB_ptr,
        nk, Lk, max_tok, log_alpha,
        BLOCK: tl.constexpr,
    ):
        """Recompute residual block-128 extra_bias ONLY for rows whose selection hit max_tok."""
        row = tl.program_id(0).to(tl.int64)
        cnt = tl.load(CNT_ptr + row)
        if cnt < max_tok:
            return
        # Re-count kept tokens per 128-key block from IDX_ptr[row, :cnt]
        for blk in range(0, nk):
            k_lo = blk * 128
            blk_sz = tl.minimum(128, Lk - k_lo)
            # Binary search / scan in sorted ascending IDX_ptr[row, :cnt]
            # Find first index >= k_lo and first index >= k_lo + 128
            lo = 0
            hi = cnt
            while lo < hi:
                mid = (lo + hi) >> 1
                v = tl.load(IDX_ptr + row * max_tok + mid)
                if v < k_lo:
                    lo = mid + 1
                else:
                    hi = mid
            start_i = lo
            lo2 = start_i
            hi2 = cnt
            k_hi = k_lo + 128
            while lo2 < hi2:
                mid = (lo2 + hi2) >> 1
                v = tl.load(IDX_ptr + row * max_tok + mid)
                if v < k_hi:
                    lo2 = mid + 1
                else:
                    hi2 = mid
            sel_blk = lo2 - start_i
            rem = tl.maximum(blk_sz - sel_blk, 0)
            eb = tl.where(rem > 0, tl.log(tl.maximum(rem, 1).to(tl.float32)) + log_alpha, float("-inf"))
            tl.store(EB_ptr + row * nk + blk, eb)

    @triton.jit
    def _bf16_hist_hi_gqa_kernel(SC_U16_ptr, HIST_HI_ptr, N, TILE: tl.constexpr):
        pid = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        idx = pid * TILE + tl.arange(0, TILE)
        m = idx < N
        bits = tl.load(SC_U16_ptr + h * N + idx.to(tl.int64), mask=m, other=0).to(tl.int32)
        is_nan = (bits & 0x7FFF) > 0x7F80
        is_neg = (bits & 0x8000) != 0
        u = tl.where(is_nan, 0, tl.where(is_neg, (~bits) & 0xFFFF, bits ^ 0x8000))
        hi = (u >> 8) & 0xFF
        h_local = tl.histogram(hi, 256, mask=m)
        bins = tl.arange(0, 256)
        tl.atomic_add(HIST_HI_ptr + h * 256 + bins, h_local)

    @triton.jit
    def _kkt_cross_head_bisect_kernel(
        HIST_HI_ptr, VBIAS_SUM_ptr, VNORM_SUM_ptr, RANK_K_OUT_ptr,
        H, gqa: tl.constexpr, N, k_target_tot, k_min, k_max, inv_Lk,
        USE_VNORM: tl.constexpr,
    ):
        """Zero-sync 1-CTA GPU bisection across all H=64 heads with GQA KV-shared vnorm shifts."""
        bins = tl.arange(0, 256)
        lo_t = -40.0
        hi_t = 20.0
        for _it in range(24):
            mid = 0.5 * (lo_t + hi_t)
            tot_cnt = 0.0
            for h in range(H):
                if USE_VNORM:
                    hk = h // gqa
                    h_sh = (tl.load(VBIAS_SUM_ptr + hk) - tl.load(VNORM_SUM_ptr + hk)) * inv_Lk
                else:
                    h_sh = 0.0
                x = mid - h_sh
                xb = x.to(tl.uint32, bitcast=True)
                b16 = ((xb >> 16) & 0xFFFF).to(tl.int32)
                is_neg = (b16 & 0x8000) != 0
                u = tl.where(is_neg, (~b16) & 0xFFFF, b16 ^ 0x8000)
                h_bin = (u >> 8) & 0xFF
                l_frac = (256.0 - (u & 0xFF).to(tl.float32)) * (1.0 / 256.0)
                hc = tl.load(HIST_HI_ptr + h * 256 + bins).to(tl.float32)
                strictly_above = tl.sum(tl.where(bins > h_bin, hc, 0.0), axis=0)
                in_bin = tl.sum(tl.where(bins == h_bin, hc, 0.0), axis=0)
                c_h = strictly_above + in_bin * l_frac
                tot_cnt += tl.minimum(tl.maximum(c_h, k_min.to(tl.float32)), k_max.to(tl.float32))
            if tot_cnt > k_target_tot.to(tl.float32):
                lo_t = mid
            else:
                hi_t = mid
        tau_star = 0.5 * (lo_t + hi_t)
        for h in range(H):
            if USE_VNORM:
                hk = h // gqa
                h_sh = (tl.load(VBIAS_SUM_ptr + hk) - tl.load(VNORM_SUM_ptr + hk)) * inv_Lk
            else:
                h_sh = 0.0
            x = tau_star - h_sh
            xb = x.to(tl.uint32, bitcast=True)
            b16 = ((xb >> 16) & 0xFFFF).to(tl.int32)
            is_neg = (b16 & 0x8000) != 0
            u = tl.where(is_neg, (~b16) & 0xFFFF, b16 ^ 0x8000)
            h_bin = (u >> 8) & 0xFF
            l_frac = (256.0 - (u & 0xFF).to(tl.float32)) * (1.0 / 256.0)
            hc = tl.load(HIST_HI_ptr + h * 256 + bins).to(tl.float32)
            strictly_above = tl.sum(tl.where(bins > h_bin, hc, 0.0), axis=0)
            in_bin = tl.sum(tl.where(bins == h_bin, hc, 0.0), axis=0)
            c_h = strictly_above + in_bin * l_frac
            k_i = tl.minimum(tl.maximum((c_h + 0.5).to(tl.int32), k_min), k_max)
            k_i = tl.minimum(tl.maximum(k_i, 1), N)
            tl.store(RANK_K_OUT_ptr + h, k_i)

    @triton.jit
    def _bf16_pick_hi_gqa_kernel(HIST_HI_ptr, RANK_K_ptr, TARGET_HI_ptr, REM_K_ptr):
        h = tl.program_id(0).to(tl.int64)
        rank_k = tl.load(RANK_K_ptr + h)
        bins = tl.arange(0, 256)
        rev_bins = 255 - bins
        cnt = tl.load(HIST_HI_ptr + h * 256 + rev_bins)
        csum = tl.cumsum(cnt, axis=0)
        prev = csum - cnt
        hit = (prev < rank_k) & (csum >= rank_k)
        hi_val = tl.sum(tl.where(hit, rev_bins, 0), axis=0)
        rem_val = tl.sum(tl.where(hit, rank_k - prev, 0), axis=0)
        tl.store(TARGET_HI_ptr + h, hi_val)
        tl.store(REM_K_ptr + h, rem_val)

    @triton.jit
    def _bf16_hist_lo_gqa_kernel(SC_U16_ptr, TARGET_HI_ptr, HIST_LO_ptr, N, TILE: tl.constexpr):
        pid = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        target_hi = tl.load(TARGET_HI_ptr + h)
        idx = pid * TILE + tl.arange(0, TILE)
        m = idx < N
        bits = tl.load(SC_U16_ptr + h * N + idx.to(tl.int64), mask=m, other=0).to(tl.int32)
        is_nan = (bits & 0x7FFF) > 0x7F80
        is_neg = (bits & 0x8000) != 0
        u = tl.where(is_nan, 0, tl.where(is_neg, (~bits) & 0xFFFF, bits ^ 0x8000))
        hi = (u >> 8) & 0xFF
        lo = u & 0xFF
        m2 = m & (hi == target_hi)
        h_local = tl.histogram(lo, 256, mask=m2)
        bins = tl.arange(0, 256)
        tl.atomic_add(HIST_LO_ptr + h * 256 + bins, h_local)

    @triton.jit
    def _bf16_pick_lo_gqa_kernel(HIST_LO_ptr, TARGET_HI_ptr, REM_K_ptr, TAU_OUT_ptr):
        h = tl.program_id(0).to(tl.int64)
        target_hi = tl.load(TARGET_HI_ptr + h)
        rem_k = tl.load(REM_K_ptr + h)
        bins = tl.arange(0, 256)
        rev_bins = 255 - bins
        cnt = tl.load(HIST_LO_ptr + h * 256 + rev_bins)
        csum = tl.cumsum(cnt, axis=0)
        prev = csum - cnt
        hit = (prev < rem_k) & (csum >= rem_k)
        lo_val = tl.sum(tl.where(hit, rev_bins, 0), axis=0)
        u = (target_hi << 8) | lo_val
        bits = tl.where(u >= 0x8000, u ^ 0x8000, (~u) & 0xFFFF)
        f32_bits = (bits << 16).to(tl.uint32)
        tau = f32_bits.to(tl.float32, bitcast=True)
        tl.store(TAU_OUT_ptr + h, tau)

    @triton.jit
    def _row_bf16_quantile_kernel(SC_U16_ptr, TH_OUT_ptr, Lsub, kth, BL: tl.constexpr):
        """Per-row exact k-th largest BF16 threshold for d_cap_max floor clamping (zero host sync)."""
        row = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, BL)
        m = j < Lsub
        bits = tl.load(SC_U16_ptr + row * Lsub + j, mask=m, other=0).to(tl.int32)
        is_nan = (bits & 0x7FFF) > 0x7F80
        is_neg = (bits & 0x8000) != 0
        u = tl.where(m, tl.where(is_nan, 0, tl.where(is_neg, (~bits) & 0xFFFF, bits ^ 0x8000)), -1)
        s = tl.sort(u, descending=True)
        u_k = tl.max(tl.where(j == kth - 1, s, 0), axis=0)
        b16 = tl.where(u_k >= 0x8000, u_k ^ 0x8000, (~u_k) & 0xFFFF)
        tau = ((b16 << 16).to(tl.uint32)).to(tl.float32, bitcast=True)
        tl.store(TH_OUT_ptr + row, tau)


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------

def unpack_bits_sm103(
    bits_u32: Tensor,
    Lk: int,
    max_tok: int,
    *,
    pad_tail: bool = False,
    out_buf: Tensor | None = None,
    cnt_buf: Tensor | None = None,
    trunc_flag: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Unpack ``bits_u32 [..., n_words]`` (uint32) into ascending int32 ``(tok_idx [..., max_tok], tok_cnt [...])``."""
    lead_shape = bits_u32.shape[:-1]
    n_words = bits_u32.shape[-1]
    R = int(math.prod(lead_shape)) if lead_shape else 1
    dev = bits_u32.device

    bits_2d = bits_u32.contiguous().view(R, n_words)
    if out_buf is not None and out_buf.numel() >= R * max_tok and out_buf.dtype == torch.int32 and out_buf.device == dev:
        out_2d = out_buf.view(-1)[: R * max_tok].view(R, max_tok)
    else:
        out_2d = torch.empty((R, max_tok), dtype=torch.int32, device=dev)
    if cnt_buf is not None and cnt_buf.numel() >= R and cnt_buf.dtype == torch.int32 and cnt_buf.device == dev:
        cnt_1d = cnt_buf.view(-1)[:R]
    else:
        cnt_1d = torch.empty((R,), dtype=torch.int32, device=dev)

    mod = _get_cuda_unpack() if bits_u32.is_cuda else None
    if mod is not None:
        tf = trunc_flag if (trunc_flag is not None and trunc_flag.is_cuda) else torch.empty(0, dtype=torch.int32, device=dev)
        mod.unpack_u32_warp(bits_2d, out_2d, cnt_1d, tf, int(Lk), 1 if pad_tail else 0)
        return out_2d.view(*lead_shape, max_tok), cnt_1d.view(*lead_shape)

    # Pure PyTorch fallback (CPU or if nvcc unavailable)
    shifts = torch.arange(32, device=dev, dtype=torch.int64)
    bits_i64 = bits_2d.to(torch.int64)
    mask = ((bits_i64.unsqueeze(-1) >> shifts) & 1).bool().reshape(R, n_words * 32)[:, :Lk]
    if pad_tail:
        out_2d.fill_(-1)
    for r in range(R):
        nz = torch.nonzero(mask[r], as_tuple=False).squeeze(-1).to(torch.int32)
        c = min(int(nz.numel()), max_tok)
        cnt_1d[r] = c
        if c > 0:
            out_2d[r, :c] = nz[:c]
    return out_2d.view(*lead_shape, max_tok), cnt_1d.view(*lead_shape)


def kkt_threshold_sm103(
    sc_bf16: Tensor,
    d_call: float,
    *,
    cross_head: bool = True,
    d_head_min: float = 0.20,
    d_cap_max: float = 0.85,
    gqa: int = 8,
    vbias_sum: Tensor | None = None,
    vnorm_sum: Tensor | None = None,
    Lk: int = 1,
    apply_row_cap: bool = True,
    ws: dict[str, Any] | None = None,
) -> Tensor:
    """Zero-sync KKT per-row normalized threshold ``[H, nq]`` FP32 from sampled ``sc_bf16 [H, nq, Lsub]``."""
    H, nq, Lsub = sc_bf16.shape
    N = nq * Lsub
    dev = sc_bf16.device
    d_cap_eff = max(float(d_cap_max), min(0.98, float(d_call) + 0.08))

    def _buf(name: str, shape: tuple[int, ...], dt: torch.dtype) -> Tensor:
        if ws is None:
            return torch.empty(shape, dtype=dt, device=dev)
        t = ws.get(name)
        if t is None or tuple(t.shape) != shape or t.dtype != dt or t.device != dev:
            t = torch.empty(shape, dtype=dt, device=dev)
            ws[name] = t
        return t

    if sc_bf16.is_cuda and triton is not None and sc_bf16.dtype == torch.bfloat16 and N > 0:
        sc_u16 = sc_bf16.contiguous().view(H, N).view(torch.uint16)
        hist_hi = _buf("kkt_hist_hi", (H, 256), torch.int32)
        hist_lo = _buf("kkt_hist_lo", (H, 256), torch.int32)
        target_hi = _buf("kkt_target_hi", (H,), torch.int32)
        rem_k = _buf("kkt_rem_k", (H,), torch.int32)
        tau_h = _buf("kkt_tau_h", (H,), torch.float32)
        rank_k = _buf("kkt_rank_k", (H,), torch.int32)
        hist_hi.zero_()
        hist_lo.zero_()
        TILE = 4096
        grid = (triton.cdiv(N, TILE), H)
        _bf16_hist_hi_gqa_kernel[grid](sc_u16, hist_hi, N, TILE=TILE, num_warps=4)
        k_glob = max(1, min(N, int(round(N * d_call))))
        if cross_head and H > 1:
            d_min_eff = min(float(d_head_min), float(d_call) * 0.85)
            d_max_eff = max(float(d_call), min(0.95, d_cap_eff - 0.03))
            k_min = max(1, min(N, int(round(N * d_min_eff))))
            k_max = max(k_min, min(N, int(round(N * d_max_eff))))
            k_tot = max(H * k_min, min(H * k_max, k_glob * H))
            use_vn = (vbias_sum is not None) and (vnorm_sum is not None) and Lk > 0
            vb_arg = vbias_sum if use_vn else rank_k
            vn_arg = vnorm_sum if use_vn else rank_k
            _kkt_cross_head_bisect_kernel[(1,)](
                hist_hi, vb_arg, vn_arg, rank_k,
                H, gqa, N, k_tot, k_min, k_max, 1.0 / max(1, Lk),
                USE_VNORM=use_vn, num_warps=4,
            )
        else:
            rank_k.fill_(k_glob)
        _bf16_pick_hi_gqa_kernel[(H,)](hist_hi, rank_k, target_hi, rem_k, num_warps=4)
        _bf16_hist_lo_gqa_kernel[grid](sc_u16, target_hi, hist_lo, N, TILE=TILE, num_warps=4)
        _bf16_pick_lo_gqa_kernel[(H,)](hist_lo, target_hi, rem_k, tau_h, num_warps=4)

        thresh_norm = tau_h.unsqueeze(-1).expand(H, nq).contiguous()
        if apply_row_cap and d_cap_eff < 1.0 and Lsub <= 4096:
            k_hi = max(1, min(Lsub, int(round(Lsub * max(0.01, d_cap_eff - 0.02)))))
            th_lo = _buf("kkt_th_lo", (H, nq), torch.float32)
            _row_bf16_quantile_kernel[(H * nq,)](
                sc_bf16.contiguous().view(H * nq, Lsub).view(torch.uint16),
                th_lo, Lsub, k_hi, BL=triton.next_power_of_2(Lsub), num_warps=4,
            )
            torch.maximum(thresh_norm, th_lo, out=thresh_norm)
        return thresh_norm

    # Exact PyTorch CPU fallback
    flat = sc_bf16.float().reshape(H, N)
    k_glob = max(1, min(N, int(round(N * d_call))))
    tau_h = flat.kthvalue(N - k_glob + 1, dim=-1).values
    thresh_norm = tau_h.unsqueeze(-1).expand(H, nq).clone()
    if d_cap_eff < 1.0:
        k_hi = max(1, min(Lsub, int(round(Lsub * max(0.01, d_cap_eff - 0.02)))))
        th_lo = sc_bf16.float().kthvalue(Lsub - k_hi + 1, dim=-1).values
        thresh_norm = torch.maximum(thresh_norm, th_lo)
    return thresh_norm


def score_subq_bitmask_sm103(
    q_lo: Tensor,
    q_hi: Tensor,
    k: Tensor,
    thresh: Tensor,
    scale: float,
    *,
    lse_delta: Tensor | None = None,
    k_bias: Tensor | None = None,
    sq_lo: Tensor | None = None,
    sq_hi: Tensor | None = None,
    sk_blk: Tensor | None = None,
    Lk: int | None = None,
    pin_first_k: int = 0,
    pin_tail_start: int | None = None,
    max_tok: int | None = None,
    emit_bias: bool = True,
    alpha: float = 1.0,
    pad_tail: bool = False,
    bm: int = 64,
    k_blks_per_cta: int = 64,
    bits_buf: Tensor | None = None,
    idx_buf: Tensor | None = None,
    cnt_buf: Tensor | None = None,
    eb_buf: Tensor | None = None,
    fixup_truncated: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """SM103 native GQA 2-prototype Sub-Q token-level selection -> ``(tok_idx, tok_cnt, extra_bias)``.

    Shapes (B=1 squeezed for MAGI-2 SP8 fast path; also accepts [Hq, nq, D]):
      - ``q_lo, q_hi``: ``[Hq, nq, D]`` BF16 (unscaled) or FP8 E4M3 (with ``sq_lo, sq_hi [Hq, nq]`` pre-scaled).
      - ``k``:
          * BF16: ``[Lk, Hkv, D]`` (model layout) or ``[Hkv, Lk_pad, D]`` (head-major)
          * FP8 E4M3: ``[Hkv, Lk_pad, D]`` with ``sk_blk [Hkv, nk]`` fp32.
      - ``thresh``: ``[Hq, nq]`` fp32.
      - ``lse_delta``: optional ``[Hq, nq]`` fp32.
      - ``k_bias``: optional ``[Hkv, nk*128]`` fp32 (or ``[Hkv, Lk]``).

    Returns ``(tok_idx [Hq, nq, max_tok] int32, tok_cnt [Hq, nq] int32, extra_bias [Hq, nq, nk] fp32 | None)``.
    """
    Hq, nq, D = q_lo.shape
    use_fp8 = q_lo.dtype == torch.float8_e4m3fn
    dev = q_lo.device

    if use_fp8:
        assert k.dtype == torch.float8_e4m3fn and k.ndim == 3
        Hkv, Lk_pad, Dk = k.shape
        Lk_eff = Lk_pad if Lk is None else int(Lk)
        sk_h, sk_l = k.stride(0), k.stride(1)
    else:
        if k.ndim == 3 and k.shape[1] <= Hq and k.shape[0] != k.shape[1] and (Lk is None or k.shape[0] == Lk):
            # Model layout [Lk, Hkv, D]
            Lk_eff, Hkv, Dk = k.shape
            sk_h, sk_l = k.stride(1), k.stride(0)
        else:
            # Head-major [Hkv, Lk, D]
            Hkv, Lk_pad, Dk = k.shape
            Lk_eff = Lk_pad if Lk is None else int(Lk)
            sk_h, sk_l = k.stride(0), k.stride(1)

    assert Dk == D and Hq % Hkv == 0
    gqa = Hq // Hkv
    M_grp = gqa * nq
    nk = (Lk_eff + 127) // 128
    n_words = (Lk_eff + 31) // 32
    mt = Lk_eff if max_tok is None else max(1, min(Lk_eff, int(max_tok)))
    pts = Lk_eff if pin_tail_start is None else int(pin_tail_start)
    log_alpha = math.log(float(alpha))

    if not q_lo.is_cuda or triton is None:
        return reference_select_tokens_subq(
            q_lo, q_hi, k, thresh, scale,
            lse_delta=lse_delta, k_bias=k_bias, sq_lo=sq_lo, sq_hi=sq_hi, sk_blk=sk_blk,
            Lk=Lk_eff, pin_first_k=pin_first_k, pin_tail_start=pts,
            max_tok=mt, emit_bias=emit_bias, alpha=alpha, pad_tail=pad_tail,
        )

    # Prepare contiguous M-grouped [Hkv, gqa * nq, D] inputs
    if use_fp8:
        qlo_in = q_lo.contiguous().view(Hkv, M_grp, D)
        qhi_in = q_hi.contiguous().view(Hkv, M_grp, D)
        assert sq_lo is not None and sq_hi is not None and sk_blk is not None
        sqlo_in = sq_lo.contiguous().view(Hkv, M_grp)
        sqhi_in = sq_hi.contiguous().view(Hkv, M_grp)
        sk_in = sk_blk.contiguous().view(Hkv, nk)
    else:
        qlo_in = (q_lo.float() * float(scale)).to(k.dtype).contiguous().view(Hkv, M_grp, D)
        qhi_in = (q_hi.float() * float(scale)).to(k.dtype).contiguous().view(Hkv, M_grp, D)
        sqlo_in = thresh  # unused placeholder
        sqhi_in = thresh
        sk_in = thresh

    th_in = thresh.float().contiguous().view(Hkv, M_grp)
    has_dlse = lse_delta is not None
    dlse_in = lse_delta.float().contiguous().view(Hkv, M_grp) if has_dlse else th_in

    has_kb = k_bias is not None
    if has_kb:
        kb_w = nk * 128
        if k_bias.shape == (Hkv, kb_w) and k_bias.is_contiguous():
            kb_in = k_bias.float()
        else:
            kb_in = F.pad(k_bias.float().contiguous(), (0, kb_w - k_bias.shape[-1]), value=0.0)
    else:
        kb_in = th_in

    if bits_buf is not None and bits_buf.numel() >= Hq * nq * n_words and bits_buf.dtype == torch.uint32 and bits_buf.device == dev:
        bits_u32 = bits_buf.view(-1)[: Hq * nq * n_words].view(Hq, nq, n_words)
    else:
        bits_u32 = torch.empty((Hq, nq, n_words), dtype=torch.uint32, device=dev)

    if emit_bias:
        if eb_buf is not None and eb_buf.numel() >= Hq * nq * nk and eb_buf.dtype == torch.float32 and eb_buf.device == dev:
            eb = eb_buf.view(-1)[: Hq * nq * nk].view(Hq, nq, nk)
        else:
            eb = torch.empty((Hq, nq, nk), dtype=torch.float32, device=dev)
    else:
        eb = None

    # Notice: unpack_bits_sm103 computes exact tok_cnt without needing atomic_add in score kernel!
    dummy_cnt = th_in
    grid = (triton.cdiv(M_grp, bm), triton.cdiv(nk, k_blks_per_cta), Hkv)
    _score_subq_bitmask_sm103_kernel[grid](
        qlo_in, qhi_in, sqlo_in, sqhi_in,
        k, sk_in, kb_in,
        th_in, dlse_in,
        bits_u32, dummy_cnt, eb if eb is not None else th_in,
        M_grp, nq, Lk_eff, nk, n_words,
        gqa=gqa,
        sq_h=qlo_in.stride(0), sq_m=qlo_in.stride(1),
        sk_h=sk_h, sk_l=sk_l,
        pin_first_k=int(pin_first_k), pin_tail_start=int(pts), log_alpha=float(log_alpha),
        K_BLKS_PER_CTA=k_blks_per_cta,
        BM=bm,
        D=D,
        USE_FP8=use_fp8,
        HAS_LSE_DELTA=has_dlse,
        HAS_KBIAS=has_kb,
        EMIT_BIAS=emit_bias,
        EMIT_CNT=False,
        num_warps=4,
        num_stages=3,
    )

    tok_idx, tok_cnt = unpack_bits_sm103(
        bits_u32, Lk_eff, mt, pad_tail=pad_tail, out_buf=idx_buf, cnt_buf=cnt_buf,
    )
    if fixup_truncated and emit_bias and eb is not None and mt < Lk_eff:
        _fixup_truncated_bias_sm103_kernel[(Hq * nq,)](
            tok_idx.view(Hq * nq, mt), tok_cnt.view(Hq * nq), eb.view(Hq * nq, nk),
            nk, Lk_eff, mt, float(log_alpha), BLOCK=128, num_warps=4,
        )
    return tok_idx, tok_cnt, eb


def reference_select_tokens_subq(
    q_lo: Tensor,
    q_hi: Tensor,
    k: Tensor,
    thresh: Tensor,
    scale: float,
    *,
    lse_delta: Tensor | None = None,
    k_bias: Tensor | None = None,
    sq_lo: Tensor | None = None,
    sq_hi: Tensor | None = None,
    sk_blk: Tensor | None = None,
    Lk: int | None = None,
    pin_first_k: int = 0,
    pin_tail_start: int | None = None,
    max_tok: int | None = None,
    emit_bias: bool = True,
    alpha: float = 1.0,
    pad_tail: bool = True,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Exact PyTorch FP32 reference matching ``score_subq_bitmask_sm103``."""
    Hq, nq, D = q_lo.shape
    use_fp8 = q_lo.dtype == torch.float8_e4m3fn
    dev = q_lo.device

    if use_fp8:
        Hkv, Lk_pad, _ = k.shape
        Lk_eff = Lk_pad if Lk is None else int(Lk)
        nk = (Lk_eff + 127) // 128
        kf = k[:, :Lk_eff, :].float()
        sk_exp = sk_blk.float().repeat_interleave(128, dim=-1)[:, :Lk_eff].unsqueeze(-1)
        kf = kf * sk_exp  # [Hkv, Lk_eff, D]
        ql = q_lo.float() * sq_lo.float().unsqueeze(-1)
        qh = q_hi.float() * sq_hi.float().unsqueeze(-1)
    else:
        if k.ndim == 3 and k.shape[1] <= Hq and k.shape[0] != k.shape[1] and (Lk is None or k.shape[0] == Lk):
            Lk_eff, Hkv, _ = k.shape
            kf = k.permute(1, 0, 2).float()
        else:
            Hkv, Lk_pad, _ = k.shape
            Lk_eff = Lk_pad if Lk is None else int(Lk)
            kf = k[:, :Lk_eff, :].float()
        ql = q_lo.float() * float(scale)
        qh = q_hi.float() * float(scale)

    gqa = Hq // Hkv
    nk = (Lk_eff + 127) // 128
    mt = Lk_eff if max_tok is None else max(1, min(Lk_eff, int(max_tok)))
    pts = Lk_eff if pin_tail_start is None else int(pin_tail_start)
    kf_exp = kf.repeat_interleave(gqa, dim=0)  # [Hq, Lk_eff, D]

    s0 = torch.bmm(ql, kf_exp.transpose(1, 2))
    s1 = torch.bmm(qh, kf_exp.transpose(1, 2))
    if lse_delta is not None:
        s1 = s1 + lse_delta.float().unsqueeze(-1)
    t = (1.0 - 0.34 * (s0 - s1).abs()).clamp_min(0.0)
    sc = torch.maximum(s0, s1) + 0.69314718 * (t * t)
    if k_bias is not None:
        kb = k_bias[:, :Lk_eff].float().repeat_interleave(gqa, dim=0)
        sc = sc + kb.unsqueeze(1)

    k_ids = torch.arange(Lk_eff, device=dev)
    pin = (k_ids < pin_first_k) | (k_ids >= pts)
    keep = (sc >= thresh.float().unsqueeze(-1)) | pin.view(1, 1, Lk_eff)

    tok_idx = torch.full((Hq, nq, mt), -1, dtype=torch.int32, device=dev)
    tok_cnt = torch.zeros((Hq, nq), dtype=torch.int32, device=dev)
    for h in range(Hq):
        for q in range(nq):
            nz = torch.nonzero(keep[h, q], as_tuple=False).squeeze(-1).to(torch.int32)
            c = min(int(nz.numel()), mt)
            tok_cnt[h, q] = c
            if c > 0:
                tok_idx[h, q, :c] = nz[:c]

    eb = None
    if emit_bias:
        log_alpha = math.log(float(alpha))
        pad = nk * 128 - Lk_eff
        keep_p = F.pad(keep, (0, pad), value=False).view(Hq, nq, nk, 128)
        valid_p = F.pad(torch.ones(Lk_eff, dtype=torch.bool, device=dev), (0, pad), value=False).view(1, 1, nk, 128)
        rem = (valid_p.sum(-1) - keep_p.sum(-1)).clamp_min(0)
        eb = torch.where(rem > 0, rem.clamp_min(1).float().log() + log_alpha, torch.full_like(rem, float("-inf"), dtype=torch.float32))
    return tok_idx, tok_cnt, eb
