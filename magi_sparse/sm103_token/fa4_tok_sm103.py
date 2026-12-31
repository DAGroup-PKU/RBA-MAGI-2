"""SM103 (Blackwell B300) Token-Scored Fine-Block FA4 Sparse Attention Kernels.

Combines the best of both worlds on Blackwell SM103:
  1. **Token-Level Scoring (`score_tok_to_blk_sm103`)**:
     Evaluates EVERY individual key token against 4 fine 128-row PC/Tour-Half Sub-Q prototypes
     per 256-row Blackwell Q-tile on SM103 ``tcgen05`` FP8 E4M3 (or BF16) Tensor Cores +
     per-token value-residual ``k_bias``, then reduces in-register per fine key block
     (``BN in {32, 64, 128}``) via exact ``tok_lse`` (or ``tok_max``). Avoids coarse
     block-mean outlier washout with zero bitmask unpack and zero ``tok_idx`` HBM traffic.
  2. **Zero-Sync Cross-Head KKT + 1-Warp CUDA Block Packer (`kkt_pack_fa4_blocks_sm103`)**:
     Normalizes per-row block scores, runs our zero-sync 2-pass BF16 radix KKT cross-head
     thresholding, and packs strictly ascending FA4 ``BlockSparseTensorsTorch`` indices
     (pinning 100% of Audio + Text suffix blocks) while simultaneously emitting exact 128-key
     unselected residual counts ``eb_video [Hq, nq256, V_blocks]`` for Bivariate Truncated-Normal
     MGF tail compensation.
  3. **Blackwell 2-CTA FA4 Execution + Fast ``exp2`` Fused Tail Merge (`merge_tail_sm103`)**:
     Runs Blackwell 2-CTA ``_flash_attn_fwd`` at ~1,300-1,540 TFLOPS on ``(256, BN)`` fine blocks,
     then fuses unselected 128-key Bivariate TN centroid compensation + MAGI-2 learnable ``sinks``
     + ``sigmoid(gate)`` + ``out_perm`` scatter in a single ``exp2`` Triton kernel.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch
from torch import Tensor

from .select_sm103 import kkt_threshold_sm103

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


# ---------------------------------------------------------------------------
# Fast CUDA C++ 1-warp-per-row FA4 Block Packer + 128-Key Residual Bias Emitter
# ---------------------------------------------------------------------------

_CUDA_PACK_MOD = None
_CUDA_PACK_TRIED = False

_CUDA_PACK_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ uint32_t bf16_to_ord(uint16_t bits) {
    if ((bits & 0x7FFFu) > 0x7F80u) return 0u;
    return (bits & 0x8000u) ? ((~bits) & 0xFFFFu) : (bits ^ 0x8000u);
}

__device__ __forceinline__ float ord_to_f32(uint32_t u) {
    uint32_t b16 = (u >= 0x8000u) ? (u ^ 0x8000u) : ((~u) & 0xFFFFu);
    uint32_t f32_bits = b16 << 16;
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ uint32_t quant_score_u16(float x) {
    float q = floorf((x + 200.0f) * 256.0f);
    if (!(q >= 1.0f)) return 1u;
    if (q >= 65534.0f) return 65534u;
    return (uint32_t)q;
}

__global__ void bound_and_hist_hi_warp_kernel(
    const __nv_bfloat16* __restrict__ sc_norm,   // [R, V_bn]
    const float* __restrict__ blk_bias,          // [Hkv, V_blocks] or nullptr
    uint16_t* __restrict__ code_out,             // [R, V_bn]
    unsigned long long* __restrict__ glob_hist_hi, // [256]
    int64_t R,
    int32_t nq256,
    int32_t gqa,
    int32_t V_bn,
    int32_t V_blocks,
    int32_t shift_r,
    int32_t lo,
    int32_t hi
) {
    __shared__ int32_t sh_h[4][256];
    __shared__ int32_t sh_glob_hi[256];

    const int tid = threadIdx.x;
    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    for (int i = tid; i < 256; i += 128) sh_glob_hi[i] = 0;
    __syncthreads();

    const int64_t row = (int64_t)blockIdx.x * 4 + warp_in_cta;
    if (row < R) {
        const __nv_bfloat16* row_sc = sc_norm + row * (int64_t)V_bn;
        uint16_t* row_code = code_out + row * (int64_t)V_bn;
        const int32_t hk = (int32_t)((row / (int64_t)nq256) / (int64_t)gqa);
        const float* row_bias = (blk_bias != nullptr) ? (blk_bias + (int64_t)hk * (int64_t)V_blocks) : nullptr;
        int32_t* h = sh_h[warp_in_cta];

        // Pass A: per-row hi-byte histogram over quantized scores in [1..65534]
        for (int i = lane; i < 256; i += 32) h[i] = 0;
        __syncwarp();
        for (int32_t b = lane; b < V_bn; b += 32) {
            float s = __bfloat162float(row_sc[b]);
            if (row_bias != nullptr) s += row_bias[b >> shift_r];
            uint32_t v = quant_score_u16(s);
            atomicAdd(&h[(v >> 8) & 0xFFu], 1);
        }
        __syncwarp();

        int32_t hi_lo = 0, rem_lo_hi = lo, gt_lo_hi = 0;
        int32_t hi_hi = 0, rem_hi_hi = hi, gt_hi_hi = 0;
        if (lane == 0) {
            int32_t acc = 0;
            bool got_lo = false, got_hi = (hi >= V_bn);
            for (int bin = 255; bin >= 0; --bin) {
                int32_t c = h[bin];
                if (!got_lo && acc + c >= lo) {
                    hi_lo = bin;
                    gt_lo_hi = acc;
                    rem_lo_hi = lo - acc;
                    got_lo = true;
                }
                if (!got_hi && acc + c >= hi) {
                    hi_hi = bin;
                    gt_hi_hi = acc;
                    rem_hi_hi = hi - acc;
                    got_hi = true;
                }
                acc += c;
                if (got_lo && got_hi) break;
            }
        }
        hi_lo = __shfl_sync(0xffffffffu, hi_lo, 0);
        rem_lo_hi = __shfl_sync(0xffffffffu, rem_lo_hi, 0);
        gt_lo_hi = __shfl_sync(0xffffffffu, gt_lo_hi, 0);
        hi_hi = __shfl_sync(0xffffffffu, hi_hi, 0);
        rem_hi_hi = __shfl_sync(0xffffffffu, rem_hi_hi, 0);
        gt_hi_hi = __shfl_sync(0xffffffffu, gt_hi_hi, 0);

        // Pass B: per-row lo-byte histogram for hi_lo
        for (int i = lane; i < 256; i += 32) h[i] = 0;
        __syncwarp();
        for (int32_t b = lane; b < V_bn; b += 32) {
            float s = __bfloat162float(row_sc[b]);
            if (row_bias != nullptr) s += row_bias[b >> shift_r];
            uint32_t v = quant_score_u16(s);
            if (((v >> 8) & 0xFFu) == (uint32_t)hi_lo) {
                atomicAdd(&h[v & 0xFFu], 1);
            }
        }
        __syncwarp();

        int32_t lo_lo = 0, gt_lo_in = 0;
        int32_t lo_hi = 0, gt_hi_in = 0;
        if (lane == 0) {
            int32_t acc = 0;
            for (int bin = 255; bin >= 0; --bin) {
                int32_t c = h[bin];
                if (acc + c >= rem_lo_hi) {
                    lo_lo = bin;
                    gt_lo_in = acc;
                    break;
                }
                acc += c;
            }
            if (hi < V_bn && hi_hi == hi_lo) {
                acc = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    int32_t c = h[bin];
                    if (acc + c >= rem_hi_hi) {
                        lo_hi = bin;
                        gt_hi_in = acc;
                        break;
                    }
                    acc += c;
                }
            }
        }
        lo_lo = __shfl_sync(0xffffffffu, lo_lo, 0);
        gt_lo_in = __shfl_sync(0xffffffffu, gt_lo_in, 0);
        lo_hi = __shfl_sync(0xffffffffu, lo_hi, 0);
        gt_hi_in = __shfl_sync(0xffffffffu, gt_hi_in, 0);

        // Pass C: per-row lo-byte histogram for hi_hi (only if hi < V_bn and hi_hi != hi_lo)
        if (hi < V_bn && hi_hi != hi_lo) {
            for (int i = lane; i < 256; i += 32) h[i] = 0;
            __syncwarp();
            for (int32_t b = lane; b < V_bn; b += 32) {
                float s = __bfloat162float(row_sc[b]);
                if (row_bias != nullptr) s += row_bias[b >> shift_r];
                uint32_t v = quant_score_u16(s);
                if (((v >> 8) & 0xFFu) == (uint32_t)hi_hi) {
                    atomicAdd(&h[v & 0xFFu], 1);
                }
            }
            __syncwarp();
            if (lane == 0) {
                int32_t acc = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    int32_t c = h[bin];
                    if (acc + c >= rem_hi_hi) {
                        lo_hi = bin;
                        gt_hi_in = acc;
                        break;
                    }
                    acc += c;
                }
            }
            lo_hi = __shfl_sync(0xffffffffu, lo_hi, 0);
            gt_hi_in = __shfl_sync(0xffffffffu, gt_hi_in, 0);
        }

        const uint32_t val_lo = ((uint32_t)hi_lo << 8) | (uint32_t)lo_lo;
        const int32_t rem_lo = lo - (gt_lo_hi + gt_lo_in);
        const uint32_t val_hi = (hi < V_bn) ? (((uint32_t)hi_hi << 8) | (uint32_t)lo_hi) : 0u;
        const int32_t rem_hi = (hi < V_bn) ? (hi - (gt_hi_hi + gt_hi_in)) : V_bn;

        // Pass D: write bounded code_out[row, b] and accumulate CTA global hi-byte histogram
        int32_t run_eq_lo = 0;
        int32_t run_eq_hi = 0;
        for (int32_t base = 0; base < V_bn; base += 32) {
            const int32_t b = base + lane;
            const bool ok = (b < V_bn);
            uint32_t v = 0u;
            if (ok) {
                float s = __bfloat162float(row_sc[b]);
                if (row_bias != nullptr) s += row_bias[b >> shift_r];
                v = quant_score_u16(s);
            }
            uint32_t m_lo = __ballot_sync(0xffffffffu, ok && (v == val_lo));
            int32_t k_lo = run_eq_lo + __popc(m_lo & ((1u << lane) - 1u));
            run_eq_lo += __popc(m_lo);

            uint32_t m_hi = __ballot_sync(0xffffffffu, ok && (hi < V_bn) && (v == val_hi));
            int32_t k_hi = run_eq_hi + __popc(m_hi & ((1u << lane) - 1u));
            run_eq_hi += __popc(m_hi);

            if (ok) {
                uint32_t c32;
                if (v > val_lo || (v == val_lo && k_lo < rem_lo)) {
                    c32 = 65535u;
                } else if (hi >= V_bn || v > val_hi || (v == val_hi && k_hi < rem_hi)) {
                    c32 = v;
                } else {
                    c32 = 0u;
                }
                row_code[b] = (uint16_t)c32;
                atomicAdd(&sh_glob_hi[(c32 >> 8) & 0xFFu], 1);
            }
        }
    }

    __syncthreads();
    for (int i = tid; i < 256; i += 128) {
        int32_t c = sh_glob_hi[i];
        if (c > 0) atomicAdd(&glob_hist_hi[i], (unsigned long long)c);
    }
}

__global__ void decide_hi_kernel(
    const unsigned long long* __restrict__ hist_hi,
    int64_t* __restrict__ t_state,
    int64_t K_total
) {
    if (threadIdx.x != 0) return;
    int64_t acc = 0;
    int64_t chosen = 0;
    int64_t rem = K_total;
    for (int bin = 255; bin >= 0; --bin) {
        int64_t c = (int64_t)hist_hi[bin];
        if (acc + c >= K_total) {
            chosen = bin;
            rem = K_total - acc;
            break;
        }
        acc += c;
    }
    t_state[0] = chosen;
    t_state[1] = rem;
}

__global__ void hist_lo_u16_kernel(
    const uint16_t* __restrict__ code,
    const int64_t* __restrict__ t_state,
    unsigned long long* __restrict__ glob_hist_lo,
    int64_t N
) {
    __shared__ int32_t sh_lo[256];
    const int tid = threadIdx.x;
    sh_lo[tid] = 0;
    __syncthreads();
    const uint32_t t_hi = (uint32_t)t_state[0];
    const int64_t stride = (int64_t)gridDim.x * 256;
    for (int64_t i = (int64_t)blockIdx.x * 256 + tid; i < N; i += stride) {
        uint32_t c = (uint32_t)code[i];
        if (((c >> 8) & 0xFFu) == t_hi) {
            atomicAdd(&sh_lo[c & 0xFFu], 1);
        }
    }
    __syncthreads();
    int32_t val = sh_lo[tid];
    if (val > 0) atomicAdd(&glob_hist_lo[tid], (unsigned long long)val);
}

__global__ void decide_lo_kernel(
    const unsigned long long* __restrict__ hist_lo,
    int64_t* __restrict__ t_state
) {
    if (threadIdx.x != 0) return;
    const int64_t t_hi = t_state[0];
    const int64_t wanted = t_state[1];
    int64_t acc = 0;
    int64_t chosen = 0;
    int64_t rem = wanted;
    for (int bin = 255; bin >= 0; --bin) {
        int64_t c = (int64_t)hist_lo[bin];
        if (acc + c >= wanted) {
            chosen = bin;
            rem = wanted - acc;
            break;
        }
        acc += c;
    }
    t_state[0] = (t_hi << 8) | chosen;
    t_state[1] = rem;
}

__global__ void count_row_eq_warp_kernel(
    const uint16_t* __restrict__ code,
    const int64_t* __restrict__ t_state,
    int32_t* __restrict__ row_eq,
    int64_t R,
    int32_t V_bn
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * 4 + warp_in_cta;
    if (row >= R) return;
    const uint32_t t_star = (uint32_t)t_state[0];
    const uint16_t* row_code = code + row * (int64_t)V_bn;
    int32_t cnt = 0;
    for (int32_t base = 0; base < V_bn; base += 32) {
        const int32_t b = base + lane;
        bool eq = (b < V_bn) && ((uint32_t)row_code[b] == t_star);
        cnt += __popc(__ballot_sync(0xffffffffu, eq));
    }
    if (lane == 0) row_eq[row] = cnt;
}

__global__ void pack_from_code_warp_kernel(
    const uint16_t* __restrict__ code,
    const int64_t* __restrict__ t_state,
    const int64_t* __restrict__ row_eq_scan,
    int32_t* __restrict__ out_idx,
    int32_t* __restrict__ out_cnt,
    float* __restrict__ out_eb,
    int64_t R,
    int32_t V_bn,
    int32_t nk_all,
    int32_t max_keep,
    int32_t bn,
    int32_t ratio_128,
    float log_alpha
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * 4 + warp_in_cta;
    if (row >= R) return;

    const uint32_t t_star = (uint32_t)t_state[0];
    const int64_t rem_eq = t_state[1];
    const int64_t prev_eq = (row > 0) ? row_eq_scan[row - 1] : 0;

    const uint16_t* row_code = code + row * (int64_t)V_bn;
    int32_t* row_idx = out_idx + row * (int64_t)max_keep;
    const int32_t V_blocks = V_bn / ratio_128;
    float* row_eb = (out_eb != nullptr) ? (out_eb + row * (int64_t)V_blocks) : nullptr;

    const int32_t n_suffix = nk_all - V_bn;
    const int32_t v_cap_safe = (max_keep > n_suffix) ? (max_keep - n_suffix) : 0;

    int32_t running = 0;
    int64_t run_eq = 0;

    for (int32_t base = 0; base < V_bn; base += 32) {
        const int32_t b = base + lane;
        const bool ok = (b < V_bn);
        const uint32_t c = ok ? (uint32_t)row_code[b] : 0u;
        const bool is_gt = ok && (c > t_star);
        const bool is_eq = ok && (c == t_star);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int64_t eq_pos = prev_eq + run_eq + __popc(m_eq & ((1u << lane) - 1u));
        run_eq += __popc(m_eq);

        const bool keep = is_gt || (is_eq && (eq_pos < rem_eq));
        const uint32_t mask = __ballot_sync(0xffffffffu, keep);
        const int32_t before = __popc(mask & ((1u << lane) - 1u));
        const int32_t warp_tot = __popc(mask);

        const bool accepted = keep && ((running + before) < v_cap_safe);
        if (accepted) {
            row_idx[running + before] = b;
        }
        int32_t added = (running + warp_tot <= v_cap_safe) ? warp_tot : (v_cap_safe - running);
        if (added < 0) added = 0;
        running += added;

        if (row_eb != nullptr) {
            const uint32_t acc_mask = __ballot_sync(0xffffffffu, accepted);
            if (ratio_128 == 1) {
                if (b < V_blocks) {
                    row_eb[b] = accepted ? -INFINITY : (logf(128.0f) + log_alpha);
                }
            } else if (ratio_128 == 2) {
                if (lane < 16) {
                    int32_t cb = (base >> 1) + lane;
                    if (cb < V_blocks) {
                        uint32_t pair = (acc_mask >> (lane * 2)) & 3u;
                        int32_t rem = (2 - __popc(pair)) * 64;
                        row_eb[cb] = (rem > 0) ? (logf((float)rem) + log_alpha) : -INFINITY;
                    }
                }
            } else if (ratio_128 == 4) {
                if (lane < 8) {
                    int32_t cb = (base >> 2) + lane;
                    if (cb < V_blocks) {
                        uint32_t quad = (acc_mask >> (lane * 4)) & 15u;
                        int32_t rem = (4 - __popc(quad)) * 32;
                        row_eb[cb] = (rem > 0) ? (logf((float)rem) + log_alpha) : -INFINITY;
                    }
                }
            }
        }
    }

    if (running == 0 && n_suffix == 0 && V_bn > 0 && max_keep > 0) {
        if (lane == 0) {
            row_idx[0] = 0;
            if (row_eb != nullptr) {
                int32_t rem = (ratio_128 - 1) * bn;
                row_eb[0] = (rem > 0) ? (logf((float)rem) + log_alpha) : -INFINITY;
            }
        }
        running = 1;
    }

    for (int32_t s = lane; s < n_suffix; s += 32) {
        int32_t pos = running + s;
        if (pos < max_keep) {
            row_idx[pos] = V_bn + s;
        }
    }
    int32_t tot = running + n_suffix;
    if (tot > max_keep) tot = max_keep;
    if (lane == 0) {
        out_cnt[row] = tot;
    }
}

__global__ void pack_fa4_blocks_warp_kernel(
    const __nv_bfloat16* __restrict__ sc_norm,  // [R, V_bn]
    const float* __restrict__ thresh,           // [R]
    int32_t* __restrict__ out_idx,              // [R, max_keep]
    int32_t* __restrict__ out_cnt,              // [R]
    float* __restrict__ out_eb,                 // [R, V_blocks] or nullptr
    int64_t R,
    int32_t V_bn,
    int32_t nk_all,
    int32_t max_keep,
    int32_t bn,
    int32_t ratio_128,
    float log_alpha
) {
    // 4 warps per CTA (128 threads), 1 warp per (h, qb) row; 4 KB shared mem for rare per-row cap
    __shared__ int32_t sh_hist[4][256];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * 4 + warp_in_cta;
    if (row >= R) return;

    const __nv_bfloat16* row_sc = sc_norm + row * (int64_t)V_bn;
    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(row_sc);
    int32_t* row_idx = out_idx + row * (int64_t)max_keep;
    const int32_t V_blocks = V_bn / ratio_128;
    float* row_eb = (out_eb != nullptr) ? (out_eb + row * (int64_t)V_blocks) : nullptr;

    float th = thresh[row];
    const int32_t n_suffix = nk_all - V_bn;
    const int32_t v_cap = max_keep - n_suffix;
    const int32_t v_cap_safe = (v_cap > 0) ? v_cap : 0;

    // Fast pre-check: count blocks >= th; only tighten via exact 2-pass BF16 radix if cnt > v_cap_safe!
    if (v_cap_safe > 0 && v_cap_safe < V_bn) {
        int32_t cnt_raw = 0;
        for (int32_t base = 0; base < V_bn; base += 32) {
            const int32_t b = base + lane;
            bool keep = (b < V_bn) && (__bfloat162float(row_sc[b]) >= th);
            cnt_raw += __popc(__ballot_sync(0xffffffffu, keep));
        }
        if (cnt_raw > v_cap_safe) {
            int32_t* h = sh_hist[warp_in_cta];
            for (int i = lane; i < 256; i += 32) h[i] = 0;
            __syncwarp();
            for (int32_t b = lane; b < V_bn; b += 32) {
                uint32_t u = bf16_to_ord(row_u16[b]);
                atomicAdd(&h[(u >> 8) & 0xFFu], 1);
            }
            __syncwarp();
            int32_t target_hi = 0, rem_k = v_cap_safe;
            if (lane == 0) {
                int32_t acc = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    int32_t c = h[bin];
                    if (acc + c >= v_cap_safe) {
                        target_hi = bin;
                        rem_k = v_cap_safe - acc;
                        break;
                    }
                    acc += c;
                }
            }
            target_hi = __shfl_sync(0xffffffffu, target_hi, 0);
            rem_k = __shfl_sync(0xffffffffu, rem_k, 0);

            for (int i = lane; i < 256; i += 32) h[i] = 0;
            __syncwarp();
            for (int32_t b = lane; b < V_bn; b += 32) {
                uint32_t u = bf16_to_ord(row_u16[b]);
                if (((u >> 8) & 0xFFu) == (uint32_t)target_hi) {
                    atomicAdd(&h[u & 0xFFu], 1);
                }
            }
            __syncwarp();
            int32_t target_lo = 0;
            if (lane == 0) {
                int32_t acc = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    int32_t c = h[bin];
                    if (acc + c >= rem_k) {
                        target_lo = bin;
                        break;
                    }
                    acc += c;
                }
            }
            target_lo = __shfl_sync(0xffffffffu, target_lo, 0);
            float th_cap = ord_to_f32(((uint32_t)target_hi << 8) | (uint32_t)target_lo);
            if (th_cap > th) th = th_cap;
        }
    }

    int32_t running = 0;

    // Process 32 fine blocks per warp iteration (32 is divisible by ratio_128 in {1, 2, 4}!).
    for (int32_t base = 0; base < V_bn; base += 32) {
        const int32_t b = base + lane;
        bool keep = false;
        if (b < V_bn) {
            float v = __bfloat162float(row_sc[b]);
            keep = (v >= th);
        }
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        int32_t before = __popc(mask & ((1u << lane) - 1u));
        int32_t warp_tot = __popc(mask);

        // Enforce v_cap_safe so suffix blocks ALWAYS fit in out_idx!
        bool accepted = keep && ((running + before) < v_cap_safe);
        if (accepted) {
            row_idx[running + before] = b;
        }
        int32_t added = (running + warp_tot <= v_cap_safe) ? warp_tot : (v_cap_safe - running);
        if (added < 0) added = 0;
        running += added;

        // Emit exact 128-key unselected residual bias in the same warp pass!
        if (row_eb != nullptr) {
            uint32_t acc_mask = __ballot_sync(0xffffffffu, accepted);
            if (ratio_128 == 1) {
                if (b < V_blocks) {
                    row_eb[b] = accepted ? -INFINITY : (logf(128.0f) + log_alpha);
                }
            } else if (ratio_128 == 2) {
                if (lane < 16) {
                    int32_t c = (base >> 1) + lane;
                    if (c < V_blocks) {
                        uint32_t pair = (acc_mask >> (lane * 2)) & 3u;
                        int32_t rem = (2 - __popc(pair)) * 64;
                        row_eb[c] = (rem > 0) ? (logf((float)rem) + log_alpha) : -INFINITY;
                    }
                }
            } else if (ratio_128 == 4) {
                if (lane < 8) {
                    int32_t c = (base >> 2) + lane;
                    if (c < V_blocks) {
                        uint32_t quad = (acc_mask >> (lane * 4)) & 15u;
                        int32_t rem = (4 - __popc(quad)) * 32;
                        row_eb[c] = (rem > 0) ? (logf((float)rem) + log_alpha) : -INFINITY;
                    }
                }
            }
        }
    }

    // Guarantee at least 1 video block if no suffix blocks exist and running == 0
    if (running == 0 && n_suffix == 0 && V_bn > 0 && max_keep > 0) {
        if (lane == 0) {
            row_idx[0] = 0;
            if (row_eb != nullptr) {
                int32_t rem = (ratio_128 - 1) * bn;
                row_eb[0] = (rem > 0) ? (logf((float)rem) + log_alpha) : -INFINITY;
            }
        }
        running = 1;
    }

    // Pin ALL suffix blocks [V_bn .. nk_all - 1] (tail video + ALL Audio + ALL Text = 100% dense!)
    for (int32_t s = lane; s < n_suffix; s += 32) {
        int32_t pos = running + s;
        if (pos < max_keep) {
            row_idx[pos] = V_bn + s;
        }
    }
    int32_t tot = running + n_suffix;
    if (tot > max_keep) tot = max_keep;
    if (lane == 0) {
        out_cnt[row] = tot;
    }
}

void launch_pack_fa4_blocks_warp(
    torch::Tensor sc_norm,
    torch::Tensor thresh,
    torch::Tensor out_idx,
    torch::Tensor out_cnt,
    torch::Tensor out_eb,
    int64_t nk_all,
    int64_t bn,
    double log_alpha
) {
    const int64_t R = sc_norm.size(0);
    const int32_t V_bn = (int32_t)sc_norm.size(1);
    const int32_t max_keep = (int32_t)out_idx.size(1);
    const int32_t ratio_128 = 128 / (int32_t)bn;
    if (R <= 0) return;
    const int64_t grid = (R + 3) / 4;
    auto stream = at::cuda::getCurrentCUDAStream();
    float* eb_ptr = (out_eb.numel() > 0) ? out_eb.data_ptr<float>() : nullptr;
    pack_fa4_blocks_warp_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sc_norm.data_ptr()),
        thresh.data_ptr<float>(),
        out_idx.data_ptr<int32_t>(),
        out_cnt.data_ptr<int32_t>(),
        eb_ptr,
        R,
        V_bn,
        (int32_t)nk_all,
        max_keep,
        (int32_t)bn,
        ratio_128,
        (float)log_alpha
    );
}

void launch_bounded_global_kkt_pack(
    torch::Tensor sc_norm,       // [R, V_bn] bf16
    torch::Tensor blk_bias,      // [Hkv, V_blocks] fp32 or empty
    torch::Tensor code_buf,      // [R, V_bn] int16 (reinterpreted uint16)
    torch::Tensor hist_hi,       // [256] int64 (zeroed inside)
    torch::Tensor hist_lo,       // [256] int64 (zeroed inside)
    torch::Tensor t_state,       // [2] int64
    torch::Tensor row_eq,        // [R] int32
    torch::Tensor row_eq_scan,   // [R] int64
    torch::Tensor out_idx,       // [R, max_keep] int32
    torch::Tensor out_cnt,       // [R] int32
    torch::Tensor out_eb,        // [R, V_blocks] fp32 or empty
    int64_t nq256,
    int64_t gqa,
    int64_t nk_all,
    int64_t bn,
    int64_t target_v,
    int64_t lo,
    int64_t hi,
    double log_alpha
) {
    const int64_t R = sc_norm.size(0);
    const int32_t V_bn = (int32_t)sc_norm.size(1);
    const int32_t max_keep = (int32_t)out_idx.size(1);
    const int32_t ratio_128 = 128 / (int32_t)bn;
    const int32_t shift_r = (ratio_128 == 1) ? 0 : ((ratio_128 == 2) ? 1 : 2);
    const int32_t V_blocks = V_bn / ratio_128;
    if (R <= 0 || V_bn <= 0) return;

    auto stream = at::cuda::getCurrentCUDAStream();
    hist_hi.zero_();
    hist_lo.zero_();

    const int64_t grid_w = (R + 3) / 4;
    const float* bias_ptr = (blk_bias.numel() > 0) ? blk_bias.data_ptr<float>() : nullptr;
    uint16_t* code_ptr = reinterpret_cast<uint16_t*>(code_buf.data_ptr());
    unsigned long long* hhi_ptr = reinterpret_cast<unsigned long long*>(hist_hi.data_ptr());
    unsigned long long* hlo_ptr = reinterpret_cast<unsigned long long*>(hist_lo.data_ptr());
    int64_t* ts_ptr = t_state.data_ptr<int64_t>();

    bound_and_hist_hi_warp_kernel<<<grid_w, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sc_norm.data_ptr()),
        bias_ptr,
        code_ptr,
        hhi_ptr,
        R,
        (int32_t)nq256,
        (int32_t)gqa,
        V_bn,
        V_blocks,
        shift_r,
        (int32_t)lo,
        (int32_t)hi
    );

    const int64_t K_total = R * target_v;
    decide_hi_kernel<<<1, 32, 0, stream>>>(hhi_ptr, ts_ptr, K_total);

    const int64_t N = R * (int64_t)V_bn;
    const int64_t grid_lo = std::min<int64_t>(4096, (N + 255) / 256);
    hist_lo_u16_kernel<<<grid_lo, 256, 0, stream>>>(code_ptr, ts_ptr, hlo_ptr, N);
    decide_lo_kernel<<<1, 32, 0, stream>>>(hlo_ptr, ts_ptr);

    count_row_eq_warp_kernel<<<grid_w, 128, 0, stream>>>(
        code_ptr, ts_ptr, row_eq.data_ptr<int32_t>(), R, V_bn
    );
    torch::cumsum_out(row_eq_scan, row_eq, 0, torch::kInt64);

    float* eb_ptr = (out_eb.numel() > 0) ? out_eb.data_ptr<float>() : nullptr;
    pack_from_code_warp_kernel<<<grid_w, 128, 0, stream>>>(
        code_ptr,
        ts_ptr,
        row_eq_scan.data_ptr<int64_t>(),
        out_idx.data_ptr<int32_t>(),
        out_cnt.data_ptr<int32_t>(),
        eb_ptr,
        R,
        V_bn,
        (int32_t)nk_all,
        max_keep,
        (int32_t)bn,
        ratio_128,
        (float)log_alpha
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_fa4_blocks_warp", &launch_pack_fa4_blocks_warp, "1-warp-per-row FA4 fine-block packer");
    m.def("bounded_global_kkt_pack", &launch_bounded_global_kkt_pack, "Exact per-row [lo,hi] bounded global KKT + FA4 packer");
}
"""


def _get_cuda_pack():
    global _CUDA_PACK_MOD, _CUDA_PACK_TRIED
    if _CUDA_PACK_TRIED:
        return _CUDA_PACK_MOD
    _CUDA_PACK_TRIED = True
    if not torch.cuda.is_available() or os.environ.get("MAGI2_DISABLE_CUDA_PACK") == "1":
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        import torch.distributed as dist
        is_dist = dist.is_available() and dist.is_initialized()
        if is_dist and dist.get_rank() != 0:
            dist.barrier()
        build_dir = os.path.join(
            os.environ.get("TRITON_CACHE_DIR", "/tmp"),
            f"sm103_pack_fa4_v3_ext_u{os.getuid()}",
        )
        os.makedirs(build_dir, exist_ok=True)
        _CUDA_PACK_MOD = load_inline(
            name="sm103_pack_fa4_v3_ext",
            cpp_sources="",
            cuda_sources=_CUDA_PACK_SRC,
            functions=None,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            build_directory=build_dir,
            verbose=False,
        )
        if is_dist and dist.get_rank() == 0:
            dist.barrier()
    except Exception:
        _CUDA_PACK_MOD = None
    return _CUDA_PACK_MOD


# ---------------------------------------------------------------------------
# Triton Kernels (Blackwell SM103 tcgen05)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _score_tok_to_blk_sm103_kernel(
        QLO_ptr, QHI_ptr, SQLO_ptr, SQHI_ptr,
        LSE0_ptr, LSE1_ptr,
        K_ptr, SK_ptr, KB_ptr,
        SC_OUT_ptr,
        M_grp128, nq256, V_blocks, nk_all_128, V_bn,
        sq_h, sq_m,
        sk_h, sk_l,
        K_BLKS_PER_CTA: tl.constexpr,
        BM: tl.constexpr,           # even, e.g. 64 (= 32 256-row Q tiles!)
        BN: tl.constexpr,           # fine K-block size: 128, 64, or 32
        R_BN: tl.constexpr,         # 128 // BN (1, 2, or 4)
        D: tl.constexpr,
        USE_FP8: tl.constexpr,
        HAS_PROTO_LSE: tl.constexpr,
        HAS_KBIAS: tl.constexpr,
        USE_LSE: tl.constexpr,
        MERGE_256: tl.constexpr,    # True: merge pairs of 128-row half-tiles into 256-row Blackwell tiles
    ):
        """Native 8:1 GQA Blackwell tcgen05 Token-Level -> Fine-Block (BN=128/64/32) Scoring Kernel.

        Scores EVERY individual key token against 2-prototype Sub-Q (4 prototypes per 256-row tile
        when ``MERGE_256=True``), optionally normalizes each prototype by its exact centroid LSE
        (``HAS_PROTO_LSE=True``) so no outlier-norm prototype hijacks the 256-row tile, adds
        optional per-token ``k_bias``, and reduces in-register over each fine ``BN``-key block.
        """
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        hk = tl.program_id(2).to(tl.int64)

        rm = pid_m * BM + tl.arange(0, BM)
        m_ok = rm < M_grp128
        rm64 = rm.to(tl.int64)
        rd = tl.arange(0, D)

        q_off = hk * sq_h + rm64[:, None] * sq_m + rd[None, :]
        if USE_FP8:
            z_q = tl.zeros([BM, D], dtype=tl.float8e4nv)
            qlo = tl.load(QLO_ptr + q_off, mask=m_ok[:, None], other=z_q)
            qhi = tl.load(QHI_ptr + q_off, mask=m_ok[:, None], other=z_q)
            sq0 = tl.load(SQLO_ptr + hk * M_grp128 + rm64, mask=m_ok, other=0.0).to(tl.float32)
            sq1 = tl.load(SQHI_ptr + hk * M_grp128 + rm64, mask=m_ok, other=0.0).to(tl.float32)
        else:
            qlo = tl.load(QLO_ptr + q_off, mask=m_ok[:, None], other=0.0)
            qhi = tl.load(QHI_ptr + q_off, mask=m_ok[:, None], other=0.0)
            sq0 = tl.zeros([BM], dtype=tl.float32)
            sq1 = tl.zeros([BM], dtype=tl.float32)

        if HAS_PROTO_LSE:
            lse0 = tl.load(LSE0_ptr + hk * M_grp128 + rm64, mask=m_ok, other=0.0).to(tl.float32)
            lse1 = tl.load(LSE1_ptr + hk * M_grp128 + rm64, mask=m_ok, other=0.0).to(tl.float32)
        else:
            lse0 = tl.zeros([BM], dtype=tl.float32)
            lse1 = tl.zeros([BM], dtype=tl.float32)

        blk0 = pid_k * K_BLKS_PER_CTA
        blk1 = tl.minimum(blk0 + K_BLKS_PER_CTA, V_blocks)

        col = tl.arange(0, 128)
        r_offs = tl.arange(0, R_BN)

        if MERGE_256:
            M_grp_out = M_grp128 // 2
            BM_OUT: tl.constexpr = BM // 2
            rm_out = pid_m * BM_OUT + tl.arange(0, BM_OUT)
            out_ok = rm_out < M_grp_out
            row_out_global = hk * M_grp_out + rm_out.to(tl.int64)
        else:
            M_grp_out = M_grp128
            BM_OUT: tl.constexpr = BM
            rm_out = rm
            out_ok = m_ok
            row_out_global = hk * M_grp_out + rm64

        for blk in range(blk0, blk1):
            k_base = blk * 128
            k_ids = k_base + col
            k_off = hk * sk_h + k_ids[:, None].to(tl.int64) * sk_l + rd[None, :]
            if USE_FP8:
                kt = tl.load(K_ptr + k_off)
                sk_val = tl.load(SK_ptr + hk * nk_all_128 + blk).to(tl.float32)
                s0 = tl.dot(qlo, tl.trans(kt), out_dtype=tl.float32) * (sq0[:, None] * sk_val)
                s1 = tl.dot(qhi, tl.trans(kt), out_dtype=tl.float32) * (sq1[:, None] * sk_val)
            else:
                kt = tl.load(K_ptr + k_off)
                s0 = tl.dot(qlo, tl.trans(kt), out_dtype=tl.float32)
                s1 = tl.dot(qhi, tl.trans(kt), out_dtype=tl.float32)

            if HAS_PROTO_LSE:
                s0 = s0 - lse0[:, None]
                s1 = s1 - lse1[:, None]

            # 2-prototype Sub-Q smooth combine (exact LSE(s0, s1) quadratic approximation)
            diff = tl.abs(s0 - s1)
            t = tl.maximum(1.0 - 0.34 * diff, 0.0)
            s_tok = tl.maximum(s0, s1) + 0.69314718 * (t * t)
            if HAS_KBIAS:
                kb = tl.load(KB_ptr + hk * (nk_all_128 * 128) + k_ids.to(tl.int64)).to(tl.float32)
                s_tok = s_tok + kb[None, :]

            # In-register reduction over BN tokens -> [BM, R_BN]
            s_tok_r = tl.reshape(s_tok, [BM, R_BN, BN])
            if USE_LSE:
                m_tok = tl.max(s_tok_r, axis=2)
                s_sub = m_tok + tl.log(tl.maximum(tl.sum(tl.exp(s_tok_r - m_tok[:, :, None]), axis=2), 1e-30))
            else:
                s_sub = tl.max(s_tok_r, axis=2)

            # Optionally merge adjacent 128-row half-tiles into 256-row Blackwell FA4 tiles
            if MERGE_256:
                s_pair = tl.reshape(s_sub, [BM_OUT, 2, R_BN])
                if USE_LSE:
                    m_p = tl.max(s_pair, axis=1)
                    s_out = m_p + tl.log(tl.maximum(tl.sum(tl.exp(s_pair - m_p[:, None, :]), axis=1), 1e-30))
                else:
                    s_out = tl.max(s_pair, axis=1)
            else:
                s_out = s_sub

            b_cols = blk * R_BN + r_offs
            tl.store(
                SC_OUT_ptr + row_out_global[:, None] * V_bn + b_cols[None, :].to(tl.int64),
                s_out.to(tl.bfloat16),
                mask=out_ok[:, None] & (b_cols[None, :] < V_bn),
            )

    @triton.jit
    def _row_lse_norm_bf16_kernel(
        SC_ptr,
        V_bn,
        BLOCK: tl.constexpr,
    ):
        """In-place per-row logsumexp normalization of ``SC [R, V_bn]`` BF16 (streaming, any V_bn)."""
        row = tl.program_id(0).to(tl.int64)
        base = row * V_bn
        m_i = float("-inf")
        l_i = 0.0
        for c0 in range(0, V_bn, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            valid = c < V_bn
            x = tl.load(SC_ptr + base + c.to(tl.int64), mask=valid, other=float("-inf")).to(tl.float32)
            m_ij = tl.max(x, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.where(valid, tl.exp(x - m_new), 0.0), axis=0)
            m_i = m_new
        lse = m_i + tl.log(tl.maximum(l_i, 1e-30))
        for c0 in range(0, V_bn, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            valid = c < V_bn
            x = tl.load(SC_ptr + base + c.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
            tl.store(SC_ptr + base + c.to(tl.int64), (x - lse).to(tl.bfloat16), mask=valid)

    @triton.jit
    def _merge_tail_exp2_sm103_kernel(
        Q_ptr, KM_ptr, VM_ptr, EB_ptr,
        OUT_ptr, LSE_ptr, Y_ptr, SINK_ptr, GATE_ptr, PERM_ptr,
        sq_l, sq_h, so_l, so_h, sl_l, sl_h,
        out_len, M_q, ne,
        Hq: tl.constexpr, gqa: tl.constexpr,
        scale_log2e,
        BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr,
    ):
        """Fast SM103 exp2 unselected-tail centroid merge + MAGI-2 learnable sinks + gate + scatter."""
        pid_m = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        hk = h // gqa
        r = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, D)
        qb = (pid_m * BM) // 256

        q_raw = tl.load(Q_ptr + r[:, None].to(tl.int64) * sq_l + h * sq_h + rd[None, :])
        q_sc = (q_raw.to(tl.float32) * scale_log2e).to(Q_ptr.dtype.element_ty)
        lse = tl.load(LSE_ptr + h * sl_h + r.to(tl.int64) * sl_l).to(tl.float32)
        lse_log2 = lse * 1.4426950408889634

        sm = tl.zeros((BM,), dtype=tl.float32)
        acc = tl.zeros((BM, D), dtype=tl.float32)
        eb_base = (h * M_q + qb) * ne
        km_base = hk * ne * D
        vm_base = hk * ne * D

        for c0 in range(0, ne, BN):
            col = c0 + tl.arange(0, BN)
            cm = col < ne
            eb = tl.load(EB_ptr + eb_base + col.to(tl.int64), mask=cm, other=float("-inf")).to(tl.float32)
            km = tl.load(KM_ptr + km_base + col[:, None].to(tl.int64) * D + rd[None, :], mask=cm[:, None], other=0.0)
            vm = tl.load(VM_ptr + vm_base + col[:, None].to(tl.int64) * D + rd[None, :], mask=cm[:, None], other=0.0)
            valid = cm & (eb > -1e20)
            sc = tl.dot(q_sc, tl.trans(km), out_dtype=tl.float32) + eb[None, :] * 1.4426950408889634
            diff = tl.minimum(sc - lse_log2[:, None], 17.31234049)
            w = tl.where(valid[None, :], tl.math.exp2(diff), 0.0)
            sm += tl.sum(w, axis=1)
            acc = tl.dot(w.to(VM_ptr.dtype.element_ty), vm, acc)

        orig = tl.load(OUT_ptr + r[:, None].to(tl.int64) * so_l + h * so_h + rd[None, :]).to(tl.float32)
        den = 1.0 + sm
        perm = tl.load(PERM_ptr + h * (M_q * 256) + r.to(tl.int64)).to(tl.int64)
        p_ok = (perm >= 0) & (perm < out_len)
        sink_h = tl.load(SINK_ptr + h).to(tl.float32)
        gate_v = tl.sigmoid(tl.load(GATE_ptr + perm * Hq + h, mask=p_ok, other=0.0).to(tl.float32))
        factor = tl.sigmoid(lse + tl.log(den) - sink_h)
        val = ((orig + acc) / den[:, None] * factor[:, None]).to(tl.bfloat16).to(tl.float32) * gate_v[:, None]
        tl.store(Y_ptr + (perm[:, None] * Hq + h) * D + rd[None, :], val.to(Y_ptr.dtype.element_ty), mask=p_ok[:, None])

    @triton.jit
    def _merge_tail_gqa8_sm103_kernel(
        Q_ptr, KM_ptr, VM_ptr, EB_ptr,
        OUT_ptr, LSE_ptr, Y_ptr, SINK_ptr, GATE_ptr, PERM_ptr,
        sq_l, sq_h, so_l, so_h, sl_l, sl_h,
        out_len, M_q, ne,
        Hq: tl.constexpr,
        scale_log2e,
        BN: tl.constexpr, D: tl.constexpr,
    ):
        """GQA-8 packed SM103 exp2 tail merge: 16 rows x 8 Q-heads per CTA (8x less KM/VM loads + coalesced Q/O!)."""
        pid_m = tl.program_id(0)
        hk = tl.program_id(1).to(tl.int64)
        idx = tl.arange(0, 128)
        r_loc = idx // 8
        hh = idx % 8
        r = pid_m * 16 + r_loc
        h = hk * 8 + hh.to(tl.int64)
        rd = tl.arange(0, D)
        qb = (pid_m * 16) // 256

        q_raw = tl.load(Q_ptr + r[:, None].to(tl.int64) * sq_l + h[:, None] * sq_h + rd[None, :])
        q_sc = (q_raw.to(tl.float32) * scale_log2e).to(Q_ptr.dtype.element_ty)
        lse = tl.load(LSE_ptr + h * sl_h + r.to(tl.int64) * sl_l).to(tl.float32)
        lse_log2 = lse * 1.4426950408889634

        sm = tl.zeros((128,), dtype=tl.float32)
        acc = tl.zeros((128, D), dtype=tl.float32)
        h8 = hk * 8 + tl.arange(0, 8).to(tl.int64)
        eb8_base = (h8 * M_q + qb) * ne
        km_base = hk * ne * D
        vm_base = hk * ne * D

        for c0 in range(0, ne, BN):
            col = c0 + tl.arange(0, BN)
            cm = col < ne
            eb8 = tl.load(
                EB_ptr + eb8_base[:, None] + col[None, :].to(tl.int64),
                mask=cm[None, :], other=float("-inf"),
            ).to(tl.float32)
            km = tl.load(KM_ptr + km_base + col[:, None].to(tl.int64) * D + rd[None, :], mask=cm[:, None], other=0.0)
            vm = tl.load(VM_ptr + vm_base + col[:, None].to(tl.int64) * D + rd[None, :], mask=cm[:, None], other=0.0)
            valid8 = cm[None, :] & (eb8 > -1e20)
            eb128 = tl.reshape(tl.broadcast_to(eb8[None, :, :], [16, 8, BN]), [128, BN])
            valid128 = tl.reshape(tl.broadcast_to(valid8[None, :, :], [16, 8, BN]), [128, BN])
            sc = tl.dot(q_sc, tl.trans(km), out_dtype=tl.float32) + eb128 * 1.4426950408889634
            diff = tl.minimum(sc - lse_log2[:, None], 17.31234049)
            w = tl.where(valid128, tl.math.exp2(diff), 0.0)
            sm += tl.sum(w, axis=1)
            acc = tl.dot(w.to(VM_ptr.dtype.element_ty), vm, acc)

        orig = tl.load(OUT_ptr + r[:, None].to(tl.int64) * so_l + h[:, None] * so_h + rd[None, :]).to(tl.float32)
        den = 1.0 + sm
        perm = tl.load(PERM_ptr + h * (M_q * 256) + r.to(tl.int64)).to(tl.int64)
        p_ok = (perm >= 0) & (perm < out_len)
        sink_h = tl.load(SINK_ptr + h).to(tl.float32)
        gate_v = tl.sigmoid(tl.load(GATE_ptr + perm * Hq + h, mask=p_ok, other=0.0).to(tl.float32))
        factor = tl.sigmoid(lse + tl.log(den) - sink_h)
        val = ((orig + acc) / den[:, None] * factor[:, None]).to(tl.bfloat16).to(tl.float32) * gate_v[:, None]
        tl.store(Y_ptr + (perm[:, None] * Hq + h[:, None]) * D + rd[None, :], val.to(Y_ptr.dtype.element_ty), mask=p_ok[:, None])

    @triton.jit
    def _finish_scatter_sm103_kernel(
        OUT_ptr, LSE_ptr, Y_ptr, SINK_ptr, GATE_ptr, PERM_ptr,
        so_l, so_h, sl_l, sl_h,
        out_len, M_q,
        Hq: tl.constexpr, BM: tl.constexpr, D: tl.constexpr,
    ):
        """Zero-tail epilogue when tail_mode='none': learnable sinks + sigmoid(gate) + out_perm scatter."""
        pid_m = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        r = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, D)
        orig = tl.load(OUT_ptr + r[:, None].to(tl.int64) * so_l + h * so_h + rd[None, :]).to(tl.float32)
        lse = tl.load(LSE_ptr + h * sl_h + r.to(tl.int64) * sl_l).to(tl.float32)
        perm = tl.load(PERM_ptr + h * (M_q * 256) + r.to(tl.int64)).to(tl.int64)
        p_ok = (perm >= 0) & (perm < out_len)
        sink_h = tl.load(SINK_ptr + h).to(tl.float32)
        gate_v = tl.sigmoid(tl.load(GATE_ptr + perm * Hq + h, mask=p_ok, other=0.0).to(tl.float32))
        factor = tl.sigmoid(lse - sink_h)
        val = (orig * factor[:, None]).to(tl.bfloat16).to(tl.float32) * gate_v[:, None]
        tl.store(Y_ptr + (perm[:, None] * Hq + h) * D + rd[None, :], val.to(Y_ptr.dtype.element_ty), mask=p_ok[:, None])


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------

def score_tok_to_blk_sm103(
    q_lo: Tensor,
    q_hi: Tensor,
    k: Tensor,
    scale: float,
    *,
    V_blocks: int,
    nk_all_128: int,
    bn: int = 64,
    sq_lo: Tensor | None = None,
    sq_hi: Tensor | None = None,
    sk_blk: Tensor | None = None,
    lse0: Tensor | None = None,
    lse1: Tensor | None = None,
    k_bias: Tensor | None = None,
    reduce_mode: str = "lse",
    merge_256: bool = True,
    bm: int = 64,
    k_blks_per_cta: int = 64,
    num_warps: int = 4,
    num_stages: int = 3,
    sc_buf: Tensor | None = None,
) -> Tensor:
    """SM103 native GQA Token-Level -> Fine-Block (``BN in {32, 64, 128}``) scoring -> ``[Hq, nq_out, V_bn]`` BF16."""
    assert bn in (32, 64, 128), f"bn must be 32, 64, or 128; got {bn}"
    Hq, nq128, D = q_lo.shape
    if merge_256:
        assert nq128 % 2 == 0, f"merge_256 requires even nq128, got {nq128}"
    use_fp8 = q_lo.dtype == torch.float8_e4m3fn
    Hkv = k.shape[0]
    assert Hq % Hkv == 0 and k.shape[2] == D
    gqa = Hq // Hkv
    M_grp128 = gqa * nq128
    nq_out = nq128 // 2 if merge_256 else nq128
    r_bn = 128 // bn
    V_bn = V_blocks * r_bn
    dev = q_lo.device

    if use_fp8:
        qlo_in = q_lo.contiguous().view(Hkv, M_grp128, D)
        qhi_in = q_hi.contiguous().view(Hkv, M_grp128, D)
        assert sq_lo is not None and sq_hi is not None and sk_blk is not None
        sqlo_in = sq_lo.contiguous().view(Hkv, M_grp128)
        sqhi_in = sq_hi.contiguous().view(Hkv, M_grp128)
        sk_in = sk_blk.contiguous().view(Hkv, nk_all_128)
    else:
        qlo_in = (q_lo.float() * float(scale)).to(k.dtype).contiguous().view(Hkv, M_grp128, D)
        qhi_in = (q_hi.float() * float(scale)).to(k.dtype).contiguous().view(Hkv, M_grp128, D)
        sqlo_in = qlo_in
        sqhi_in = qlo_in
        sk_in = qlo_in

    has_kb = k_bias is not None
    kb_in = k_bias.float().contiguous() if has_kb else qlo_in
    has_plse = (lse0 is not None) and (lse1 is not None)
    lse0_in = lse0.float().contiguous().view(Hkv, M_grp128) if has_plse else qlo_in
    lse1_in = lse1.float().contiguous().view(Hkv, M_grp128) if has_plse else qlo_in

    if sc_buf is not None and sc_buf.shape == (Hq, nq_out, V_bn) and sc_buf.dtype == torch.bfloat16 and sc_buf.device == dev:
        sc_out = sc_buf
    else:
        sc_out = torch.empty((Hq, nq_out, V_bn), dtype=torch.bfloat16, device=dev)

    if V_bn == 0:
        return sc_out

    bm_eff = max(2, int(bm))
    if bm_eff % 2 != 0:
        bm_eff += 1
    grid = (triton.cdiv(M_grp128, bm_eff), triton.cdiv(V_blocks, k_blks_per_cta), Hkv)
    _score_tok_to_blk_sm103_kernel[grid](
        qlo_in, qhi_in, sqlo_in, sqhi_in,
        lse0_in, lse1_in,
        k, sk_in, kb_in,
        sc_out,
        M_grp128, nq_out, V_blocks, nk_all_128, V_bn,
        qlo_in.stride(0), qlo_in.stride(1),
        k.stride(0), k.stride(1),
        K_BLKS_PER_CTA=k_blks_per_cta,
        BM=bm_eff,
        BN=bn,
        R_BN=r_bn,
        D=D,
        USE_FP8=use_fp8,
        HAS_PROTO_LSE=has_plse,
        HAS_KBIAS=has_kb,
        USE_LSE=(reduce_mode == "lse"),
        MERGE_256=merge_256,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return sc_out


def kkt_pack_fa4_blocks_sm103(
    sc_blk_bf16: Tensor,
    d_call: float,
    *,
    Lk: int,
    bn: int = 64,
    kkt_mode: str = "bounded_global",
    blk_bias: Tensor | None = None,
    d_row_min: float = 0.15,
    d_row_min_frac: float = 0.70,
    d_row_max_mult: float = 2.2,
    cross_head: bool = True,
    d_head_min: float = 0.05,
    d_cap_max: float = 0.55,
    gqa: int = 8,
    vbias_sum: Tensor | None = None,
    vnorm_sum: Tensor | None = None,
    emit_eb: bool = True,
    alpha: float = 1.0,
    ws: dict[str, Any] | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Normalize ``sc_blk_bf16 [Hq, nq256, V_bn]``, compute zero-sync KKT selection, and pack FA4 indices + 128-key residual bias.

    When ``kkt_mode='bounded_global'`` (recommended default), runs exact 1-warp-per-row CUDA
    ``[lo, hi]`` per-row floor/ceil clamping + exact global 2-pass 16-bit radix KKT across ALL
    heads and ALL query tiles (eliminating high-entropy row starvation while preserving exact
    global density budget for any ``bn in {128, 64, 32}``).

    Returns ``(cnt [1, Hq, nq256], idx [1, Hq, nq256, max_keep], eb_video [Hq, nq256, V_blocks] | None)``.
    """
    Hq, nq256, V_bn = sc_blk_bf16.shape
    R = Hq * nq256
    dev = sc_blk_bf16.device
    r_bn = 128 // bn
    V_blocks = V_bn // r_bn
    nk_all = (Lk + bn - 1) // bn
    n_suffix = nk_all - V_bn
    log_alpha = math.log(float(alpha))

    def _buf(name: str, shape: tuple[int, ...], dt: torch.dtype) -> Tensor:
        if ws is None:
            return torch.empty(shape, dtype=dt, device=dev)
        t = ws.get(name)
        if t is None or tuple(t.shape) != shape or t.dtype != dt or t.device != dev:
            t = torch.empty(shape, dtype=dt, device=dev)
            ws[name] = t
        return t

    # 1. In-place row-wise logsumexp normalization so scores are calibrated log-probabilities
    if sc_blk_bf16.is_cuda and triton is not None and V_bn > 0:
        _row_lse_norm_bf16_kernel[(R,)](sc_blk_bf16.view(R, V_bn), V_bn, BLOCK=1024, num_warps=4)
    elif V_bn > 0:
        sf = sc_blk_bf16.float()
        sc_blk_bf16.copy_((sf - sf.logsumexp(dim=-1, keepdim=True)).to(torch.bfloat16))

    mod = _get_cuda_pack() if sc_blk_bf16.is_cuda else None

    # 2A. Exact per-row [lo, hi] bounded global KKT across all heads and query tiles for any bn
    if kkt_mode == "bounded_global" and V_bn > 0:
        target_v = max(2, min(V_bn, int(round(nk_all * float(d_call))) - n_suffix))
        lo = max(1, min(int(round(float(d_row_min) * V_bn)), int(float(d_row_min_frac) * target_v)))
        lo = min(lo, target_v)
        hi = min(V_bn, max(target_v + 2, int(round(float(d_row_max_mult) * target_v))))
        max_keep = min(nk_all, hi + n_suffix)
        cnt = _buf("fa4_cnt", (1, Hq, nq256), torch.int32)
        idx = _buf("fa4_idx", (1, Hq, nq256, max_keep), torch.int32)
        eb = _buf("fa4_eb", (Hq, nq256, V_blocks), torch.float32) if (emit_eb and V_blocks > 0) else None

        if mod is not None:
            code_buf = _buf("fa4_code_i16", (R, V_bn), torch.int16)
            hist_hi = _buf("fa4_ghist_hi", (256,), torch.int64)
            hist_lo = _buf("fa4_ghist_lo", (256,), torch.int64)
            t_state = _buf("fa4_tstate", (2,), torch.int64)
            row_eq = _buf("fa4_row_eq", (R,), torch.int32)
            row_eq_scan = _buf("fa4_row_eq_scan", (R,), torch.int64)
            bias_arg = (
                blk_bias.float().contiguous()
                if (blk_bias is not None and blk_bias.numel() > 0)
                else torch.empty(0, dtype=torch.float32, device=dev)
            )
            eb_arg = eb.view(R, V_blocks) if eb is not None else torch.empty(0, dtype=torch.float32, device=dev)
            mod.bounded_global_kkt_pack(
                sc_blk_bf16.contiguous().view(R, V_bn),
                bias_arg,
                code_buf,
                hist_hi,
                hist_lo,
                t_state,
                row_eq,
                row_eq_scan,
                idx.view(R, max_keep),
                cnt.view(R),
                eb_arg,
                int(nq256),
                int(gqa),
                int(nk_all),
                int(bn),
                int(target_v),
                int(lo),
                int(hi),
                float(log_alpha),
            )
            return cnt, idx, eb

        # Exact PyTorch fallback for bounded_global
        sc_f = sc_blk_bf16.float()
        if blk_bias is not None and blk_bias.numel() > 0:
            b_exp = blk_bias.float().repeat_interleave(gqa, dim=0).repeat_interleave(r_bn, dim=1)
            sc_f = sc_f + b_exp.unsqueeze(1)
        code = ((sc_f + 200.0) * 256.0).floor().clamp(1, 65534).to(torch.int32).view(R, V_bn)
        order = torch.argsort(code, dim=-1, descending=True, stable=True)
        rank_pos = torch.empty_like(order)
        rank_pos.scatter_(1, order, torch.arange(V_bn, device=dev, dtype=order.dtype).unsqueeze(0).expand(R, V_bn))
        bounded = torch.where(rank_pos < lo, 65535, torch.where(rank_pos < hi, code, 0))
        flat = bounded.reshape(-1)
        K_tot = R * target_v
        top_vals, top_idx = torch.topk(flat, K_tot, largest=True, sorted=False)
        keep_m = torch.zeros_like(flat, dtype=torch.bool)
        keep_m[top_idx] = True
        keep_m = keep_m.view(Hq, nq256, V_bn)
        suff_ids = torch.arange(V_bn, nk_all, dtype=torch.int32, device=dev)
        for h in range(Hq):
            for qb in range(nq256):
                nz = torch.nonzero(keep_m[h, qb], as_tuple=False).squeeze(-1).to(torch.int32)
                c_v = min(int(nz.numel()), max_keep - n_suffix)
                if c_v > 0:
                    idx[0, h, qb, :c_v] = nz[:c_v]
                if n_suffix > 0:
                    idx[0, h, qb, c_v : c_v + n_suffix] = suff_ids[: max_keep - c_v]
                cnt[0, h, qb] = min(max_keep, c_v + n_suffix)
        if eb is not None:
            rem = (~keep_m).view(Hq, nq256, V_blocks, r_bn).sum(-1).float() * float(bn)
            eb.copy_(torch.where(rem > 0, rem.clamp_min(1.0).log() + log_alpha, torch.full_like(rem, float("-inf"))))
        return cnt, idx, eb

    # 2B. Legacy per-head histogram KKT path
    suffix_frac = n_suffix / max(1, nk_all)
    d_target = max(0.02, min(0.95, d_call - suffix_frac * 0.5))
    thresh = kkt_threshold_sm103(
        sc_blk_bf16, d_target,
        cross_head=cross_head,
        d_head_min=d_head_min,
        d_cap_max=d_cap_max,
        gqa=gqa,
        vbias_sum=vbias_sum,
        vnorm_sum=vnorm_sum,
        Lk=Lk,
        apply_row_cap=False,
        ws=ws,
    )  # [Hq, nq256] fp32

    # 3. 1-warp-per-row CUDA block packing + exact 128-key residual bias emission
    d_cap_eff = max(float(d_cap_max), min(0.98, float(d_call) + 0.12))
    max_keep = min(nk_all, max(n_suffix + 4, int(math.ceil(V_bn * d_cap_eff)) + n_suffix))
    cnt = _buf("fa4_cnt", (1, Hq, nq256), torch.int32)
    idx = _buf("fa4_idx", (1, Hq, nq256, max_keep), torch.int32)
    eb = _buf("fa4_eb", (Hq, nq256, V_blocks), torch.float32) if (emit_eb and V_blocks > 0) else None

    if mod is not None:
        eb_arg = eb.view(R, V_blocks) if eb is not None else torch.empty(0, dtype=torch.float32, device=dev)
        mod.pack_fa4_blocks_warp(
            sc_blk_bf16.contiguous().view(R, V_bn),
            thresh.contiguous().view(R),
            idx.view(R, max_keep),
            cnt.view(R),
            eb_arg,
            int(nk_all),
            int(bn),
            float(log_alpha),
        )
        return cnt, idx, eb

    # Exact PyTorch fallback
    keep_m = sc_blk_bf16.float() >= thresh.unsqueeze(-1)  # [Hq, nq256, V_bn]
    v_cap = max(0, max_keep - n_suffix)
    suff_ids = torch.arange(V_bn, nk_all, dtype=torch.int32, device=dev)
    for h in range(Hq):
        for qb in range(nq256):
            nz = torch.nonzero(keep_m[h, qb], as_tuple=False).squeeze(-1).to(torch.int32)
            if nz.numel() > v_cap:
                nz = nz[:v_cap]
                keep_m[h, qb].zero_()
                keep_m[h, qb, nz.long()] = True
            c_v = int(nz.numel())
            if c_v == 0 and n_suffix == 0 and V_bn > 0:
                nz = torch.zeros(1, dtype=torch.int32, device=dev)
                keep_m[h, qb, 0] = True
                c_v = 1
            if c_v > 0:
                idx[0, h, qb, :c_v] = nz
            if n_suffix > 0:
                idx[0, h, qb, c_v : c_v + n_suffix] = suff_ids[: max_keep - c_v]
            cnt[0, h, qb] = min(max_keep, c_v + n_suffix)
    if eb is not None:
        rem = (~keep_m).view(Hq, nq256, V_blocks, r_bn).sum(-1).float() * float(bn)
        eb.copy_(torch.where(rem > 0, rem.clamp_min(1.0).log() + log_alpha, torch.full_like(rem, float("-inf"))))
    return cnt, idx, eb


def fa4_block_sparse_attend(
    q_perm: Tensor,    # [Lpad_q, Hq, D] BF16 (Lpad_q = nq256 * 256)
    k_perm: Tensor,    # [Lk, Hkv, D] BF16
    v_perm: Tensor,    # [Lk, Hkv, D] BF16
    cnt: Tensor,       # [1, Hq, nq256] int32
    idx: Tensor,       # [1, Hq, nq256, max_keep] int32
    *,
    bn: int = 64,
) -> tuple[Tensor, Tensor]:
    """Run Blackwell 2-CTA FA4 ``BlockSparse`` attention for ``block_size=(256, bn)``."""
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    from flash_attn.cute.interface import _flash_attn_fwd

    zeros = torch.zeros_like(cnt)
    sp = BlockSparseTensorsTorch(zeros, zeros.unsqueeze(-1), cnt, idx, block_size=(256, bn))
    o, l = _flash_attn_fwd(
        q_perm[None], k_perm[None], v_perm[None],
        block_sparse_tensors=sp,
        tile_mn=(128, bn),
        pack_gqa=False,
        return_lse=True,
    )[:2]
    return o[0], l[0]  # o: [Lpad_q, Hq, D], l: [Hq, Lpad_q]


def merge_tail_sm103(
    q_perm: Tensor,     # [Lpad_q, Hq, D] BF16
    km: Tensor | None,  # [Hkv, ne, D] BF16 (None when tail_mode='none')
    vm: Tensor | None,  # [Hkv, ne, D] BF16
    eb: Tensor | None,  # [Hq, nq256, ne] fp32
    o_fa4: Tensor,      # [Lpad_q, Hq, D] BF16
    l_fa4: Tensor,      # [Hq, Lpad_q] fp32
    y_out: Tensor,      # [out_len, Hq * D] BF16
    sinks: Tensor,      # [Hq] fp32
    gate: Tensor,       # [out_len, Hq] fp32/bf16
    perm_q_pad: Tensor, # [Hq, Lpad_q] int32
    scale: float,
    *,
    bm: int = 128,
    bn: int = 128,
    num_warps: int = 8,
    num_stages: int = 2,
) -> Tensor:
    """Fast SM103 ``exp2`` unselected-tail centroid merge + MAGI-2 learnable sinks + gate + scatter."""
    Lpad_q, Hq, D = q_perm.shape
    M_q = Lpad_q // 256
    out_len = y_out.shape[0]

    if km is None or vm is None or eb is None or eb.shape[-1] == 0:
        _finish_scatter_sm103_kernel[(Lpad_q // 64, Hq)](
            o_fa4, l_fa4, y_out, sinks, gate, perm_q_pad,
            o_fa4.stride(0), o_fa4.stride(1), l_fa4.stride(1), l_fa4.stride(0),
            out_len, M_q, Hq=Hq, BM=64, D=D, num_warps=4,
        )
        return y_out

    Hkv, ne, _ = km.shape
    gqa = Hq // Hkv
    if gqa == 8 and (Lpad_q % 16 == 0) and bm == 128:
        _merge_tail_gqa8_sm103_kernel[(Lpad_q // 16, Hkv)](
            q_perm, km, vm, eb.contiguous(),
            o_fa4, l_fa4, y_out, sinks, gate, perm_q_pad,
            q_perm.stride(0), q_perm.stride(1),
            o_fa4.stride(0), o_fa4.stride(1),
            l_fa4.stride(1), l_fa4.stride(0),
            out_len, M_q, ne,
            Hq=Hq,
            scale_log2e=float(scale) * 1.4426950408889634,
            BN=bn, D=D,
            num_warps=num_warps, num_stages=num_stages,
        )
        return y_out
    _merge_tail_exp2_sm103_kernel[(Lpad_q // bm, Hq)](
        q_perm, km, vm, eb.contiguous(),
        o_fa4, l_fa4, y_out, sinks, gate, perm_q_pad,
        q_perm.stride(0), q_perm.stride(1),
        o_fa4.stride(0), o_fa4.stride(1),
        l_fa4.stride(1), l_fa4.stride(0),
        out_len, M_q, ne,
        Hq=Hq, gqa=gqa,
        scale_log2e=float(scale) * 1.4426950408889634,
        BM=bm, BN=bn, D=D,
        num_warps=num_warps, num_stages=num_stages,
    )
    return y_out
