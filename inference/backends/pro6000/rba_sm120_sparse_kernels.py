# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""SM120 Native Triton 3.6 Sparse Attention Core Kernels (`rba_sm120_sparse_kernels`).

Designed for 8x RTX PRO 6000 Blackwell (`sm_120a`, 96 GiB GDDR7, dual-socket PCIe, zero NVLink):
  - Strictly respects SM120 `99 KB` (`101,376 B`) per-SM shared memory limit (`BM=64, BN=64, num_stages=2`
    using `<= 64-80 KB` SMEM; zero SM100 `tcgen05` and zero SM90 WGMMA).
  - Full 64-bit `tl.int64` pointer arithmetic across all loads/stores so `L = 227,300+` (`10s 720p`) never
    overflows 32-bit `int32` indexing.
  - 1D flattened `tl.program_id(0)` grids everywhere so `gridDim.y` and `gridDim.z` are always `1` (`< 65535`).
  - `SparseWorkspacePool`: preallocated & Q-tile-chunked scratch manager capping total sparse workspace
    memory to `<= 3.5 GiB/GPU` even at `L = 227,300` (never materializes unchunked `[1, 64, Nq, Nk]` float32
    tables when `Nq * Nk` is large).
  - Native 8:1 GQA (`Hk` divides `Hq`, zero KV head expansion), optional `share_gqa_router=True` (`8x` fewer
    score rows), `head_lpt=True` descending work-count scheduling, fused Bivariate Truncated-Normal MGF tail
    centroids (`O_corr` + exact pre-sink natural-log `base_e_lse = LSE_sparse + ln(1 + tail_mass)`), and
    exact PyTorch CPU fallbacks for offline unit verification.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


SM120_MAX_SMEM_BYTES: int = 101_376
DEFAULT_MAX_WORKSPACE_BYTES: int = int(3.5 * (1024**3))  # <= 3.5 GiB/GPU hard cap
DEFAULT_MAX_SCORE_SLAB_BYTES: int = 256 * (1024**2)  # 256 MiB Q-chunked score/tail slab cap
FP8_E4M3_MAX: float = 448.0
_LOG2E: float = 1.4426950408889634
_LN2: float = 0.6931471805599453
_HAS_TORCH_FP8: bool = hasattr(torch, "float8_e4m3fn")
FP8_DTYPE: torch.dtype = torch.float8_e4m3fn if _HAS_TORCH_FP8 else torch.float16


def _gqa_ratio(hq: int, hk: int, caller: str) -> int:
    if hk <= 0 or hq <= 0 or (hq % hk) != 0:
        raise ValueError(f"{caller}: KV head dim ({hk}) must positive-divide Q head dim ({hq})")
    return hq // hk


def _elem_size(dtype: torch.dtype) -> int:
    if _HAS_TORCH_FP8 and dtype == torch.float8_e4m3fn:
        return 1
    return torch.empty((), dtype=dtype).element_size()


def _quantize_fp8_rows_torch(x_f32: Tensor, scale_mult: float = 1.0) -> tuple[Tensor, Tensor]:
    """Per-row (`[..., D]`) symmetric FP8 E4M3 quantization on CUDA or CPU."""
    amax = x_f32.abs().amax(dim=-1)
    raw_scale = (amax / FP8_E4M3_MAX).clamp(min=1e-12)
    q_scaled = (x_f32 / raw_scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    if _HAS_TORCH_FP8:
        q_fp8 = q_scaled.to(torch.float8_e4m3fn)
    else:
        q_fp8 = q_scaled.to(torch.float16)
    return q_fp8.contiguous(), (raw_scale * float(scale_mult)).to(torch.float32).contiguous()


# ---------------------------------------------------------------------------
# 1. Preallocated / Q-Tile-Chunked Workspace Manager (`<= 3.5 GiB/GPU`)
# ---------------------------------------------------------------------------


class SparseWorkspacePool:
    """Per-device preallocated & Q-tile-chunked scratch manager enforcing `<= 3.5 GiB/GPU` memory budget.

    Prevents allocating large `[B, 64, Nq, Nk]` float32 tables when `Nq * Nk` is large (e.g. `L = 227,300` ->
    `Nq = Nk = 1,776`) by providing reusable named backing slabs and automatic Q-block chunk sizing.
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        *,
        max_bytes: int = DEFAULT_MAX_WORKSPACE_BYTES,
        max_score_slab_bytes: int = DEFAULT_MAX_SCORE_SLAB_BYTES,
    ) -> None:
        self.device = torch.device(device)
        self.max_bytes = int(max_bytes)
        self.max_score_slab_bytes = min(int(max_score_slab_bytes), self.max_bytes // 4)
        self._slabs: dict[str, Tensor] = {}

    def allocated_bytes(self) -> int:
        return sum(int(t.numel()) * _elem_size(t.dtype) for t in self._slabs.values())

    def clear(self) -> None:
        self._slabs.clear()

    def recommended_q_chunk(
        self,
        batch_size: int,
        heads: int,
        nq: int,
        nk: int,
        *,
        elem_bytes: int = 4,
        align: int = 32,
        slab_budget_bytes: Optional[int] = None,
    ) -> int:
        """Compute Q-block chunk size `<= nq` keeping `[B, heads, q_chunk, nk]` within `slab_budget_bytes`."""
        if nq <= 0:
            return 1
        budget = self.max_score_slab_bytes if slab_budget_bytes is None else int(slab_budget_bytes)
        bytes_per_q = max(1, int(batch_size) * int(heads) * max(1, int(nk)) * int(elem_bytes))
        if nq * bytes_per_q <= budget:
            return nq
        raw_q = max(1, budget // bytes_per_q)
        if raw_q >= align:
            raw_q = (raw_q // align) * align
        return max(1, min(nq, raw_q))

    def get_buffer(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
        """Return a view of shape `shape` and `dtype` from named reusable backing storage within `max_bytes`."""
        numel = 1
        for s in shape:
            numel *= max(0, int(s))
        eb = _elem_size(dtype)
        req_bytes = max(numel, 1) * eb
        if req_bytes > self.max_bytes:
            raise MemoryError(
                f"SparseWorkspacePool: buffer {name!r} of shape {shape} ({req_bytes / (1024**3):.2f} GiB) "
                f"exceeds workspace hard limit ({self.max_bytes / (1024**3):.2f} GiB); use Q-block chunking"
            )

        existing = self._slabs.get(name)
        if existing is not None and existing.device == self.device:
            cur_bytes = int(existing.numel()) * _elem_size(existing.dtype)
            if existing.dtype == dtype and existing.numel() >= max(numel, 1):
                return existing.narrow(0, 0, numel).view(shape) if numel > 0 else existing.narrow(0, 0, 0).view(shape)
            # Release outdated slab first before checking budget
            del self._slabs[name]
            del existing
            _ = cur_bytes

        # Reclaim unused slabs if adding `req_bytes` would exceed `self.max_bytes`
        if self.allocated_bytes() + req_bytes > self.max_bytes:
            self._slabs.clear()

        backing = torch.empty((max(numel, 1),), dtype=dtype, device=self.device)
        self._slabs[name] = backing
        return backing.narrow(0, 0, numel).view(shape)


_WORKSPACE_POOLS: dict[tuple[str, int], SparseWorkspacePool] = {}


def get_sparse_workspace_pool(
    device: torch.device | str,
    *,
    max_bytes: int = DEFAULT_MAX_WORKSPACE_BYTES,
) -> SparseWorkspacePool:
    dev = torch.device(device)
    idx = 0 if dev.index is None else int(dev.index)
    key = (dev.type, idx)
    pool = _WORKSPACE_POOLS.get(key)
    if pool is None or pool.max_bytes != int(max_bytes):
        pool = SparseWorkspacePool(dev, max_bytes=max_bytes)
        _WORKSPACE_POOLS[key] = pool
    return pool


def clear_sparse_workspace_pools() -> None:
    for pool in list(_WORKSPACE_POOLS.values()):
        pool.clear()
    _WORKSPACE_POOLS.clear()


# ---------------------------------------------------------------------------
# 2. SM120 Native Triton 3.6 Kernels (1D Grid, Int64 Pointers, <= 80 KB SMEM)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _fused_q_prototypes_fp8_kernel(
        Q_ptr,
        PERM_ptr,
        VALID_ptr,
        QP_ptr,
        QM_ptr,
        QEX2_ptr,
        QFP8_ptr,
        QSCALE_ptr,
        QPEX2_ptr,
        L_q,
        L_pad,
        Hq,
        nq,
        scale,
        sq_b,
        sq_l,
        sq_h,
        sp_b,
        sp_h,
        sp_l,
        sv_b,
        sv_h,
        sv_l,
        sqp_b,
        sqp_l,
        sqp_h,
        HAS_PERM: tl.constexpr,
        HAS_VALID: tl.constexpr,
        SUBQ_MODE: tl.constexpr,  # 0: mean, 1: pc, 2: tour_half
        PC_ITERS: tl.constexpr,
        SUB: tl.constexpr,
        D: tl.constexpr,
    ):
        """1-launch fused Q 128-aligned permute + moments (qm, qex2) + PC/tour 2-proto + FP8 E4M3 quant."""
        z64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        nq64 = nq + z64
        hq64 = Hq + z64
        blk = pid % nq64
        bh = pid // nq64
        b = bh // hq64
        h = bh % hq64

        lq64 = L_q + z64
        lpad64 = L_pad + z64
        sqb64 = sq_b + z64
        sql64 = sq_l + z64
        sqh64 = sq_h + z64
        sqpb64 = sqp_b + z64
        sqpl64 = sqp_l + z64
        sqph64 = sqp_h + z64
        spb64 = sp_b + z64
        sph64 = sp_h + z64
        spl64 = sp_l + z64
        svb64 = sv_b + z64
        svh64 = sv_h + z64
        svl64 = sv_l + z64

        base_r = blk * 128
        rd = tl.arange(0, D).to(tl.int64)

        acc = tl.zeros([D], dtype=tl.float32)
        acc2 = tl.zeros([D], dtype=tl.float32)
        acc_lo = tl.zeros([D], dtype=tl.float32)
        acc_hi = tl.zeros([D], dtype=tl.float32)
        cnt = tl.zeros([], dtype=tl.int32)
        cnt_lo = tl.zeros([], dtype=tl.int32)
        cnt_hi = tl.zeros([], dtype=tl.int32)

        for off in tl.static_range(0, 128, SUB):
            r = base_r + off + tl.arange(0, SUB).to(tl.int64)
            in_pad = r < lpad64
            if HAS_PERM:
                src = tl.load(PERM_ptr + b * spb64 + h * sph64 + r * spl64, mask=in_pad, other=-1).to(tl.int64)
            else:
                src = tl.where(r < lq64, r, -1).to(tl.int64)

            if HAS_VALID:
                vq = tl.load(VALID_ptr + b * svb64 + h * svh64 + r * svl64, mask=in_pad, other=0) != 0
            else:
                vq = in_pad

            valid = in_pad & vq & (src >= 0) & (src < lq64)
            src_safe = tl.where(valid, src, 0).to(tl.int64)
            x = tl.load(
                Q_ptr + b * sqb64 + src_safe[:, None] * sql64 + h * sqh64 + rd[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            tl.store(
                QP_ptr + b * sqpb64 + r[:, None] * sqpl64 + h * sqph64 + rd[None, :],
                x,
                mask=in_pad[:, None],
            )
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

        inv_cnt = 1.0 / tl.maximum(cnt, 1).to(tl.float32)
        mu = acc * inv_cnt
        ex2 = acc2 * inv_cnt
        qlo = tl.where(cnt_lo > 0, acc_lo * (1.0 / tl.maximum(cnt_lo, 1).to(tl.float32)), mu)
        qhi = tl.where(cnt_hi > 0, acc_hi * (1.0 / tl.maximum(cnt_hi, 1).to(tl.float32)), mu)

        if SUBQ_MODE == 0:
            qlo = mu
            qhi = mu
        elif SUBQ_MODE == 1:
            u = qlo - qhi
            u_norm = tl.sqrt(tl.sum(u * u, axis=0)) + 1e-8
            u = u * (1.0 / u_norm)

            for _it in tl.static_range(0, PC_ITERS):
                unew = tl.zeros([D], dtype=tl.float32)
                for off in tl.static_range(0, 128, SUB):
                    r = base_r + off + tl.arange(0, SUB).to(tl.int64)
                    in_pad = r < lpad64
                    if HAS_PERM:
                        src = tl.load(PERM_ptr + b * spb64 + h * sph64 + r * spl64, mask=in_pad, other=-1).to(tl.int64)
                    else:
                        src = tl.where(r < lq64, r, -1).to(tl.int64)
                    if HAS_VALID:
                        vq = tl.load(VALID_ptr + b * svb64 + h * svh64 + r * svl64, mask=in_pad, other=0) != 0
                    else:
                        vq = in_pad
                    valid = in_pad & vq & (src >= 0) & (src < lq64)
                    x = tl.load(
                        QP_ptr + b * sqpb64 + r[:, None] * sqpl64 + h * sqph64 + rd[None, :],
                        mask=valid[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    dq = tl.where(valid[:, None], x - mu[None, :], 0.0)
                    proj = tl.sum(dq * u[None, :], axis=1)
                    unew += tl.sum(dq * proj[:, None], axis=0)
                unorm = tl.sqrt(tl.sum(unew * unew, axis=0))
                u = tl.where(unorm > 1e-8, unew * (1.0 / tl.maximum(unorm, 1e-8)), u)

            sum_hi = tl.zeros([D], dtype=tl.float32)
            sum_lo = tl.zeros([D], dtype=tl.float32)
            p_cnt_hi = tl.zeros([], dtype=tl.int32)
            p_cnt_lo = tl.zeros([], dtype=tl.int32)
            for off in tl.static_range(0, 128, SUB):
                r = base_r + off + tl.arange(0, SUB).to(tl.int64)
                in_pad = r < lpad64
                if HAS_PERM:
                    src = tl.load(PERM_ptr + b * spb64 + h * sph64 + r * spl64, mask=in_pad, other=-1).to(tl.int64)
                else:
                    src = tl.where(r < lq64, r, -1).to(tl.int64)
                if HAS_VALID:
                    vq = tl.load(VALID_ptr + b * svb64 + h * svh64 + r * svl64, mask=in_pad, other=0) != 0
                else:
                    vq = in_pad
                valid = in_pad & vq & (src >= 0) & (src < lq64)
                x = tl.load(
                    QP_ptr + b * sqpb64 + r[:, None] * sqpl64 + h * sqph64 + rd[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(tl.float32)
                dq = tl.where(valid[:, None], x - mu[None, :], 0.0)
                proj = tl.sum(dq * u[None, :], axis=1)
                m_hi = valid & (proj >= 0.0)
                m_lo = valid & (proj < 0.0)
                sum_hi += tl.sum(tl.where(m_hi[:, None], x, 0.0), axis=0)
                sum_lo += tl.sum(tl.where(m_lo[:, None], x, 0.0), axis=0)
                p_cnt_hi += tl.sum(m_hi.to(tl.int32), axis=0)
                p_cnt_lo += tl.sum(m_lo.to(tl.int32), axis=0)
            qhi = tl.where(p_cnt_hi > 0, sum_hi * (1.0 / tl.maximum(p_cnt_hi, 1).to(tl.float32)), mu)
            qlo = tl.where(p_cnt_lo > 0, sum_lo * (1.0 / tl.maximum(p_cnt_lo, 1).to(tl.float32)), mu)

        # Match BF16 prototype precision before FP8 E4M3 quantization
        qlo_f = qlo.to(QP_ptr.dtype.element_ty).to(tl.float32)
        qhi_f = qhi.to(QP_ptr.dtype.element_ty).to(tl.float32)

        m_off = (bh * nq64 + blk) * D + rd
        tl.store(QM_ptr + m_off, mu)
        tl.store(QEX2_ptr + m_off, ex2)
        tl.store(QPEX2_ptr + m_off, 0.5 * (qlo_f * qlo_f + qhi_f * qhi_f))

        inv_max = 1.0 / 448.0
        sc_lo = tl.maximum(tl.max(tl.abs(qlo_f), axis=0) * inv_max, 1e-12)
        sc_hi = tl.maximum(tl.max(tl.abs(qhi_f), axis=0) * inv_max, 1e-12)
        qlo_u8 = tl.minimum(tl.maximum(qlo_f * (1.0 / sc_lo), -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        qhi_u8 = tl.minimum(tl.maximum(qhi_f * (1.0 / sc_hi), -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)

        pair_base = (bh * nq64 + blk) * 2
        tl.store(QFP8_ptr + pair_base * D + rd, qlo_u8)
        tl.store(QFP8_ptr + (pair_base + 1) * D + rd, qhi_u8)
        tl.store(QSCALE_ptr + pair_base, sc_lo * scale)
        tl.store(QSCALE_ptr + pair_base + 1, sc_hi * scale)

    @triton.jit
    def _fused_kv_block_stats_fp8_kernel(
        KP_ptr,
        VP_ptr,
        BLKSZ_ptr,
        KMEAN_ptr,
        VMEAN_ptr,
        KVAR_ptr,
        KFP8_ptr,
        KSCALE_ptr,
        VRES_RAW_ptr,
        VNORM_BLK_SUM_ptr,
        EFF_BSZ_OUT_ptr,
        Lk,
        Hk,
        nk,
        sk_b,
        sk_l,
        sk_h,
        sv_b,
        sv_l,
        sv_h,
        sbs_b,
        sbs_h,
        sbs_n,
        BLOCK_K: tl.constexpr,
        SUB: tl.constexpr,
        D: tl.constexpr,
    ):
        """1-pass fused per-block K/V mean, K variance, FP8 E4M3 K centroid, V residual lognorm & V lognorm sum."""
        z64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        nk64 = nk + z64
        hk64 = Hk + z64
        blk = pid % nk64
        bh = pid // nk64
        b = bh // hk64
        h = bh % hk64

        lk64 = Lk + z64
        skb64 = sk_b + z64
        skl64 = sk_l + z64
        skh64 = sk_h + z64
        svb64 = sv_b + z64
        svl64 = sv_l + z64
        svh64 = sv_h + z64

        bsz_in = tl.load(BLKSZ_ptr + b * (sbs_b + z64) + h * (sbs_h + z64) + blk * (sbs_n + z64)).to(
            tl.int64
        )
        base = blk * BLOCK_K
        rem_lk = tl.maximum(lk64 - base, 0)
        eff_bsz = tl.minimum(tl.maximum(bsz_in, 0), tl.minimum(tl.full((), BLOCK_K, dtype=tl.int64), rem_lk))
        tl.store(EFF_BSZ_OUT_ptr + bh * nk64 + blk, eff_bsz.to(tl.int32))

        rd = tl.arange(0, D).to(tl.int64)
        k_bh = KP_ptr + b * skb64 + h * skh64
        v_bh = VP_ptr + b * svb64 + h * svh64

        k_acc = tl.zeros([D], dtype=tl.float32)
        k_acc2 = tl.zeros([D], dtype=tl.float32)
        v_acc = tl.zeros([D], dtype=tl.float32)
        vn_sum = tl.zeros([], dtype=tl.float32)

        for off in tl.static_range(0, BLOCK_K, SUB):
            loc = off + tl.arange(0, SUB).to(tl.int64)
            r = base + loc
            m = (loc < eff_bsz) & (r < lk64)
            kx = tl.load(k_bh + r[:, None] * skl64 + rd[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            vx = tl.load(v_bh + r[:, None] * svl64 + rd[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            k_acc += tl.sum(kx, axis=0)
            k_acc2 += tl.sum(kx * kx, axis=0)
            v_acc += tl.sum(vx, axis=0)
            vn_tok = tl.log(tl.maximum(tl.sqrt(tl.maximum(tl.sum(vx * vx, axis=1), 1e-12)), 1e-6))
            vn_sum += tl.sum(tl.where(m, vn_tok, 0.0), axis=0)

        inv_cnt = 1.0 / tl.maximum(eff_bsz, 1).to(tl.float32)
        k_mu = tl.where(eff_bsz > 0, k_acc * inv_cnt, 0.0)
        v_mu = tl.where(eff_bsz > 0, v_acc * inv_cnt, 0.0)
        k_var = tl.where(eff_bsz > 0, tl.maximum(k_acc2 * inv_cnt - k_mu * k_mu, 0.0), 0.0)

        out_off = (bh * nk64 + blk) * D + rd
        tl.store(KMEAN_ptr + out_off, k_mu)
        tl.store(VMEAN_ptr + out_off, v_mu)
        tl.store(KVAR_ptr + out_off, k_var)

        sc_k = tl.maximum(tl.max(tl.abs(k_mu), axis=0) * (1.0 / 448.0), 1e-12)
        k_scaled = tl.where(eff_bsz > 0, tl.minimum(tl.maximum(k_mu * (1.0 / sc_k), -448.0), 448.0), 0.0)
        k_u8 = k_scaled.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(KFP8_ptr + out_off, k_u8)
        tl.store(KSCALE_ptr + bh * nk64 + blk, tl.where(eff_bsz > 0, sc_k, 0.0))

        vres_sum = tl.zeros([], dtype=tl.float32)
        for off in tl.static_range(0, BLOCK_K, SUB):
            loc = off + tl.arange(0, SUB).to(tl.int64)
            r = base + loc
            m = (loc < eff_bsz) & (r < lk64)
            vx = tl.load(v_bh + r[:, None] * svl64 + rd[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            diff = vx - v_mu[None, :]
            lv = tl.log(tl.maximum(tl.sqrt(tl.maximum(tl.sum(diff * diff, axis=1), 1e-12)), 1e-6))
            vres_sum += tl.sum(tl.where(m, lv, 0.0), axis=0)

        vres_blk = tl.where(eff_bsz > 0, vres_sum * inv_cnt, 0.0)
        tl.store(VRES_RAW_ptr + bh * nk64 + blk, vres_blk)
        tl.store(VNORM_BLK_SUM_ptr + bh * nk64 + blk, vn_sum)

    @triton.jit
    def _finalize_kv_vnorm_center_kernel(
        VRES_ptr,
        VNORM_BLK_SUM_ptr,
        EFF_BSZ_ptr,
        HEAD_LOG_VNORM_ptr,
        nk,
        BLOCK_NK: tl.constexpr,
    ):
        """Deterministic 0-atomic reduction across `nk` blocks to emit `head_log_vnorm` and center `v_res_lognorm`."""
        bh = tl.program_id(0).to(tl.int64)
        nk64 = nk + tl.zeros((), dtype=tl.int64)
        base = bh * nk64

        tot_toks = tl.zeros([], dtype=tl.float32)
        tot_vn = tl.zeros([], dtype=tl.float32)
        tot_vr_blks = tl.zeros([], dtype=tl.float32)
        tot_vr = tl.zeros([], dtype=tl.float32)

        for k0 in range(0, nk, BLOCK_NK):
            idx = k0 + tl.arange(0, BLOCK_NK).to(tl.int64)
            m = idx < nk64
            bsz = tl.load(EFF_BSZ_ptr + base + idx, mask=m, other=0).to(tl.float32)
            vn = tl.load(VNORM_BLK_SUM_ptr + base + idx, mask=m, other=0.0)
            vr = tl.load(VRES_ptr + base + idx, mask=m, other=0.0)
            pos = m & (bsz > 0.0)
            tot_toks += tl.sum(tl.where(pos, bsz, 0.0), axis=0)
            tot_vn += tl.sum(tl.where(pos, vn, 0.0), axis=0)
            tot_vr_blks += tl.sum(tl.where(pos, 1.0, 0.0), axis=0)
            tot_vr += tl.sum(tl.where(pos, vr, 0.0), axis=0)

        head_vn = tl.where(tot_toks > 0.0, tot_vn / tl.maximum(tot_toks, 1.0), 0.0)
        tl.store(HEAD_LOG_VNORM_ptr + bh, head_vn)

        vr_mean = tl.where(tot_vr_blks > 0.0, tot_vr / tl.maximum(tot_vr_blks, 1.0), 0.0)
        for k0 in range(0, nk, BLOCK_NK):
            idx = k0 + tl.arange(0, BLOCK_NK).to(tl.int64)
            m = idx < nk64
            bsz = tl.load(EFF_BSZ_ptr + base + idx, mask=m, other=0)
            vr = tl.load(VRES_ptr + base + idx, mask=m, other=0.0)
            centered = tl.where(bsz > 0, vr - vr_mean, 0.0)
            tl.store(VRES_ptr + base + idx, centered, mask=m)

    @triton.jit
    def _pool_gqa_q_pair_fp8_kernel(
        QFP8_IN_ptr,
        QSC_IN_ptr,
        QFP8_OUT_ptr,
        QSC_OUT_ptr,
        Hk,
        nq2,
        GQA: tl.constexpr,
        D: tl.constexpr,
    ):
        """Pool `GQA` Q-heads' FP8 prototype pairs into 1 shared KV-group prototype pair (`8x` fewer score rows)."""
        z64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        nq2_64 = nq2 + z64
        hk64 = Hk + z64
        row = pid % nq2_64
        bh_k = pid // nq2_64
        b = bh_k // hk64
        hk = bh_k % hk64

        rd = tl.arange(0, D).to(tl.int64)
        hq_total = hk64 * GQA
        acc = tl.zeros([D], dtype=tl.float32)
        for g in tl.static_range(0, GQA):
            hq = hk * GQA + g
            in_row = (b * hq_total + hq) * nq2_64 + row
            qv = tl.load(QFP8_IN_ptr + in_row * D + rd).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            qs = tl.load(QSC_IN_ptr + in_row).to(tl.float32)
            acc += qv * qs
        mu = acc * (1.0 / GQA)
        sc = tl.maximum(tl.max(tl.abs(mu), axis=0) * (1.0 / 448.0), 1e-12)
        q_out = tl.minimum(tl.maximum(mu * (1.0 / sc), -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        out_row = bh_k * nq2_64 + row
        tl.store(QFP8_OUT_ptr + out_row * D + rd, q_out)
        tl.store(QSC_OUT_ptr + out_row, sc)

    @triton.jit
    def _score_subq_2proto_fp8_kernel(
        QFP8_ptr,
        QSC_ptr,
        KFP8_ptr,
        KSC_ptr,
        BLKSZ_ptr,
        VRES_ptr,
        SCORES_ptr,
        LSE0_ptr,
        DLSE_ptr,
        H_out,
        Hk,
        nq_total,
        q_offset,
        q_chunk_len,
        nk,
        beta_kbias,
        sbs_b,
        sbs_h,
        sbs_n,
        GQA: tl.constexpr,
        HAS_VRES: tl.constexpr,
        NORMALIZE_LSE: tl.constexpr,
        USE_MAX_COMBINE: tl.constexpr,
        STORE_LSE: tl.constexpr,
        BQ: tl.constexpr,  # 32 -> BM = 64 FP8 rows (8 KB SMEM)
        BN: tl.constexpr,  # 64 -> BN = 64 FP8 rows (8 KB SMEM)
        D: tl.constexpr,
    ):
        """SM120 Native FP8 E4M3 Tensor Core 2-prototype Sub-Q block/cluster scorer (`<= 24 KB` SMEM, 0 intermediate HBM)."""
        z64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        n_q_tiles = tl.cdiv(q_chunk_len, BQ) + z64
        q_tile = pid % n_q_tiles
        bh_out = pid // n_q_tiles

        hout64 = H_out + z64
        hk64 = Hk + z64
        nq64 = nq_total + z64
        qchunk64 = q_chunk_len + z64
        qoff64 = q_offset + z64
        nk64 = nk + z64
        sbs_b64 = sbs_b + z64
        sbs_h64 = sbs_h + z64
        sbs_n64 = sbs_n + z64

        b = bh_out // hout64
        h_out = bh_out % hout64
        h_kv = h_out // GQA
        bh_kv = b * hk64 + h_kv

        # Pack rows [0..BQ-1] = proto 0 and [BQ..2*BQ-1] = proto 1 so one [64, 128] x [128, 64] FP8 MMA scores both!
        r64 = tl.arange(0, 2 * BQ).to(tl.int64)
        proto = r64 // BQ
        q_loc = q_tile * BQ + (r64 % BQ)
        q_glob = qoff64 + q_loc
        q_valid = (q_loc < qchunk64) & (q_glob < nq64)

        rd = tl.arange(0, D).to(tl.int64)
        q_row_idx = (bh_out * nq64 + q_glob) * 2 + proto
        q_fp8 = tl.load(QFP8_ptr + q_row_idx[:, None] * D + rd[None, :], mask=q_valid[:, None], other=0).to(
            tl.float8e4nv, bitcast=True
        )
        q_sc = tl.load(QSC_ptr + q_row_idx, mask=q_valid, other=0.0).to(tl.float32)

        k_base = KFP8_ptr + bh_kv * nk64 * D
        ks_base = KSC_ptr + bh_kv * nk64
        bsz_base = BLKSZ_ptr + b * sbs_b64 + h_kv * sbs_h64

        # Pass 1: exact online FP32 LSE for prototype 0 and prototype 1 across all `nk` K-blocks
        m_i = tl.full([2 * BQ], -1e30, dtype=tl.float32)
        l_i = tl.zeros([2 * BQ], dtype=tl.float32)

        for k0 in range(0, nk, BN):
            kn = k0 + tl.arange(0, BN).to(tl.int64)
            k_in = kn < nk64
            bsz = tl.load(bsz_base + kn * sbs_n64, mask=k_in, other=0).to(tl.int32)
            k_ok = k_in & (bsz > 0)
            log_sz = tl.where(k_ok, tl.log(tl.maximum(bsz, 1).to(tl.float32)), float("-inf"))

            k_fp8 = tl.load(k_base + kn[:, None] * D + rd[None, :], mask=k_ok[:, None], other=0).to(
                tl.float8e4nv, bitcast=True
            )
            k_sc = tl.load(ks_base + kn, mask=k_ok, other=0.0).to(tl.float32)

            raw = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32)
            s = raw * (q_sc[:, None] * k_sc[None, :]) + log_sz[None, :]
            s = tl.where(k_ok[None, :], s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(tl.exp(s - m_new[:, None]), axis=1)
            m_i = m_new

        empty_row = l_i <= 0.0
        lse_both = tl.where(empty_row, 0.0, m_i + tl.log(tl.maximum(l_i, 1e-38)))
        lse_pair = tl.permute(tl.reshape(lse_both, [2, BQ]), [1, 0])
        lse0, lse1 = tl.split(lse_pair)
        dlse = lse0 - lse1

        ql_32 = q_tile * BQ + tl.arange(0, BQ).to(tl.int64)
        qg_32 = qoff64 + ql_32
        qv_32 = (ql_32 < qchunk64) & (qg_32 < nq64)

        if STORE_LSE:
            tl.store(LSE0_ptr + bh_out * qchunk64 + ql_32, lse0, mask=qv_32)
            tl.store(DLSE_ptr + bh_out * qchunk64 + ql_32, dlse, mask=qv_32)

        # Pass 2: combine 2-prototype logits (`max` or exact `logaddexp`) + optional value-residual bias
        sc_out_base = SCORES_ptr + (bh_out * qchunk64 + ql_32[:, None]) * nk64
        vres_base = VRES_ptr + bh_kv * nk64

        for k0 in range(0, nk, BN):
            kn = k0 + tl.arange(0, BN).to(tl.int64)
            k_in = kn < nk64
            bsz = tl.load(bsz_base + kn * sbs_n64, mask=k_in, other=0).to(tl.int32)
            k_ok = k_in & (bsz > 0)
            log_sz = tl.where(k_ok, tl.log(tl.maximum(bsz, 1).to(tl.float32)), float("-inf"))

            k_fp8 = tl.load(k_base + kn[:, None] * D + rd[None, :], mask=k_ok[:, None], other=0).to(
                tl.float8e4nv, bitcast=True
            )
            k_sc = tl.load(ks_base + kn, mask=k_ok, other=0.0).to(tl.float32)

            raw = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32)
            s = raw * (q_sc[:, None] * k_sc[None, :]) + log_sz[None, :]
            s_pair = tl.permute(tl.reshape(s, [2, BQ, BN]), [1, 2, 0])
            s0, s1 = tl.split(s_pair)

            if NORMALIZE_LSE:
                a = s0 - lse0[:, None]
                b_logit = s1 - lse1[:, None]
            else:
                a = s0
                b_logit = s1 + dlse[:, None]

            hi_ab = tl.maximum(a, b_logit)
            if USE_MAX_COMBINE:
                comb = hi_ab
            else:
                diff_ab = tl.minimum(tl.abs(a - b_logit), 80.0)
                comb = hi_ab + tl.log(1.0 + tl.exp(-diff_ab))

            if HAS_VRES:
                vr = tl.load(vres_base + kn, mask=k_ok, other=0.0).to(tl.float32)
                comb = comb + beta_kbias * vr[None, :]

            comb = tl.where(k_ok[None, :], comb, float("-inf"))
            tl.store(
                sc_out_base + kn[None, :],
                comb.to(SCORES_ptr.dtype.element_ty),
                mask=qv_32[:, None] & k_in[None, :],
            )

    @triton.jit
    def _bivar_tn_tail_bias_flat_kernel(
        UNSEL_ptr,
        BLKSZ_ptr,
        J_ptr,
        JP_ptr,
        MU_ptr,
        TH_ptr,
        OUT_ptr,
        N_tot,
        H_out,
        Hk,
        q_chunk_len,
        q_offset,
        nk,
        c_sig_s2,
        log_alpha,
        sig2_cap,
        tn_rho,
        sun_b,
        sun_h,
        sun_q,
        sun_k,
        sbs_b,
        sbs_h,
        sbs_n,
        HAS_RHO_Q: tl.constexpr,
        HAS_TH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1D-grid Bivariate Truncated-Normal MGF tail log-bias kernel (`tl.int64` safe)."""
        z64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        ntot64 = N_tot + z64
        m = offs < ntot64

        hout64 = H_out + z64
        hk64 = Hk + z64
        qc64 = q_chunk_len + z64
        qoff64 = q_offset + z64
        nk64 = nk + z64
        gqa = hout64 // hk64

        k_idx = offs % nk64
        row = offs // nk64
        q_loc = row % qc64
        bh = row // qc64
        b = bh // hout64
        h = bh % hout64
        h_kv = h // gqa
        q_glob = qoff64 + q_loc

        unsel_off = (
            b * (sun_b + z64)
            + h * (sun_h + z64)
            + q_glob * (sun_q + z64)
            + k_idx * (sun_k + z64)
        )
        bsz_off = b * (sbs_b + z64) + h_kv * (sbs_h + z64) + k_idx * (sbs_n + z64)

        rem = tl.load(UNSEL_ptr + unsel_off, mask=m, other=0.0).to(tl.float32)
        bsz_raw = tl.load(BLKSZ_ptr + bsz_off, mask=m, other=0).to(tl.float32)
        active = m & (rem > 0.5) & (bsz_raw > 0.5)
        bsz = tl.maximum(bsz_raw, 1.0)

        j = tl.maximum(tl.load(J_ptr + offs, mask=active, other=0.0).to(tl.float32), 0.0)
        sig2 = tl.minimum(c_sig_s2 * j, sig2_cap)
        sig = tl.sqrt(sig2)

        if HAS_RHO_Q:
            jp = tl.maximum(tl.load(JP_ptr + offs, mask=active, other=0.0).to(tl.float32), 0.0)
            rho = tl.sqrt(tl.minimum(tl.maximum(jp / tl.maximum(j, 1e-8), 0.0), 1.0)) * tn_rho
        else:
            rho = tn_rho

        p = tl.minimum(tl.maximum(rem / bsz, 1e-6), 1.0)
        is_full = p >= 0.999999
        z_p = tl.extra.cuda.libdevice.normcdfinv(tl.minimum(p, 0.999999))
        if HAS_TH:
            mu_b = tl.load(MU_ptr + offs, mask=active, other=0.0).to(tl.float32)
            th_r = tl.load(TH_ptr + row, mask=active, other=1e30).to(tl.float32)
            z_th = (th_r - mu_b) / tl.maximum(sig, 1e-6)
            z = tl.where(is_full, z_th, tl.minimum(z_p, z_th))
        else:
            z = z_p

        x = z - rho * sig
        cdf_x = tl.maximum(tl.extra.cuda.libdevice.normcdf(tl.maximum(x, -5.0)), 1e-30)
        log_phi_exact = tl.log(cdf_x)
        xm = tl.maximum(-x, 1.0)
        log_phi_asymp = -0.5 * x * x - tl.log(xm) - 0.9189385332046727
        log_phi = tl.where(x > -5.0, log_phi_exact, log_phi_asymp)
        if not HAS_TH:
            log_phi = tl.where(is_full, 0.0, log_phi)

        val = tl.where(active, tl.log(bsz) + log_alpha + 0.5 * sig2 + log_phi, float("-inf"))
        tl.store(OUT_ptr + offs, val, mask=m)

    @triton.jit
    def _quant_4d_per_row_fp8_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        L_len,
        H_dim,
        sx_b,
        sx_l,
        sx_h,
        D: tl.constexpr,
    ):
        """1D-grid per-(b, l, h) FP8 E4M3 row quantizer for `main_precision='fp8'` (`[B, L, H, D]`)."""
        z64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        h64 = H_dim + z64
        l64 = L_len + z64
        h = pid % h64
        rem = pid // h64
        l_idx = rem % l64
        b = rem // l64

        rd = tl.arange(0, D).to(tl.int64)
        x = tl.load(
            X_ptr + b * (sx_b + z64) + l_idx * (sx_l + z64) + h * (sx_h + z64) + rd
        ).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(x), axis=0) * (1.0 / 448.0), 1e-12)
        xq_u8 = tl.minimum(tl.maximum(x * (1.0 / sc), -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(Q_ptr + pid * D + rd, xq_u8)
        tl.store(S_ptr + pid, sc)

    @triton.jit
    def _gather_kv_extra_sm120_kernel(
        QP_ptr,
        KP_ptr,
        VP_ptr,
        QFP8_ptr,
        QSC_ptr,
        KFP8_ptr,
        KSC_ptr,
        SEL_IDX_ptr,
        SEL_CNT_ptr,
        BLKSZ_ptr,
        KMEAN_ptr,
        VMEAN_ptr,
        TAIL_BIAS_ptr,
        WORK_ORDER_ptr,
        OUT_INV_PERM_ptr,
        SINKS_ptr,
        GATE_ptr,
        OUT_ptr,
        LSE_ptr,
        L_qp,
        L_valid_q,
        L_out,
        Lk,
        Hq,
        nq,
        max_k,
        nk_extra,
        n_q_tiles_per_bh,
        scale_log2,
        sq_b,
        sq_l,
        sq_h,
        sk_b,
        sk_l,
        sk_h,
        sv_b,
        sv_l,
        sv_h,
        ssi_b,
        ssi_h,
        ssi_q,
        ssi_k,
        ssc_b,
        ssc_h,
        ssc_q,
        sbs_b,
        sbs_h,
        sbs_n,
        skm_b,
        skm_h,
        skm_n,
        svm_b,
        svm_h,
        svm_n,
        stb_b,
        stb_h,
        stb_q,
        stb_n,
        sop_b,
        sop_h,
        sop_l,
        sg_b,
        sg_l,
        sg_h,
        so_b,
        so_l,
        so_h,
        sl_b,
        sl_h,
        sl_l,
        GQA_KV: tl.constexpr,
        GQA_SEL: tl.constexpr,
        GQA_CM: tl.constexpr,
        GQA_TB: tl.constexpr,
        Q_BLK_SZ: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BM: tl.constexpr,  # 64
        BN: tl.constexpr,  # 64 (or 32 if BLOCK_K == 32)
        D: tl.constexpr,  # 128
        MAIN_FP8: tl.constexpr,
        USE_LPT: tl.constexpr,
        HAS_VALID_BLKSZ: tl.constexpr,
        HAS_TAIL: tl.constexpr,
        HAS_OUT_INV_PERM: tl.constexpr,
        HAS_SINKS: tl.constexpr,
        HAS_GATE: tl.constexpr,
    ):
        """SM120 Native 8:1 GQA Sparse Gather-KV + Fused Tail Centroid Online Softmax (`<= 80 KB` SMEM)."""
        z64 = tl.zeros((), dtype=tl.int64)
        raw_pid = tl.program_id(0).to(tl.int64)
        if USE_LPT:
            task = tl.load(WORK_ORDER_ptr + raw_pid).to(tl.int64)
        else:
            task = raw_pid

        nqt64 = n_q_tiles_per_bh + z64
        hq64 = Hq + z64
        hk64 = hq64 // GQA_KV
        lqp64 = L_qp + z64
        lvq64 = L_valid_q + z64
        lout64 = L_out + z64
        lk64 = Lk + z64
        nq64 = nq + z64
        nk_ex64 = nk_extra + z64

        pm = task % nqt64
        bh = task // nqt64
        b = bh // hq64
        h = bh % hq64

        kv_h = h // GQA_KV
        sel_h = h // GQA_SEL
        cm_h = h // GQA_CM
        tb_h = h // GQA_TB

        rm = pm * BM + tl.arange(0, BM).to(tl.int64)
        rd = tl.arange(0, D).to(tl.int64)
        q_ok = (rm < lqp64) & (rm < lvq64)
        q_blk = (pm * BM) // Q_BLK_SZ
        if q_blk >= nq64:
            return

        # Load Q tile once (BF16 for `"bf16"` + tail centroids, or FP8 + per-row scale for `"fp8"`)
        q_bf16 = tl.load(
            QP_ptr + b * (sq_b + z64) + rm[:, None] * (sq_l + z64) + h * (sq_h + z64) + rd[None, :],
            mask=q_ok[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        if MAIN_FP8:
            q_fp8_row = (b * lqp64 + rm) * hq64 + h
            q_fp8 = tl.load(
                QFP8_ptr + q_fp8_row[:, None] * D + rd[None, :],
                mask=q_ok[:, None],
                other=0,
            ).to(tl.float8e4nv, bitcast=True)
            q_sc = tl.load(QSC_ptr + q_fp8_row, mask=q_ok, other=0.0).to(tl.float32)

        n_sel = tl.load(
            SEL_CNT_ptr + b * (ssc_b + z64) + sel_h * (ssc_h + z64) + q_blk * (ssc_q + z64)
        ).to(tl.int32)
        n_sel = tl.minimum(tl.maximum(n_sel, 0), max_k)
        sel_row_ptr = (
            SEL_IDX_ptr + b * (ssi_b + z64) + sel_h * (ssi_h + z64) + q_blk * (ssi_q + z64)
        )
        ssi_k64 = ssi_k + z64

        k_bh_ptr = KP_ptr + b * (sk_b + z64) + kv_h * (sk_h + z64)
        v_bh_ptr = VP_ptr + b * (sv_b + z64) + kv_h * (sv_h + z64)
        skl64 = sk_l + z64
        svl64 = sv_l + z64
        bsz_bh_ptr = BLKSZ_ptr + b * (sbs_b + z64) + kv_h * (sbs_h + z64)
        sbs_n64 = sbs_n + z64

        m_i = tl.full([BM], -1e30, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        # 1) Main attention over selected K blocks/clusters (or 1-token discrete indices when BLOCK_K == 1)
        if BLOCK_K == 1:
            for j0 in range(0, n_sel, BN):
                jj = j0 + tl.arange(0, BN).to(tl.int64)
                in_sel = jj < n_sel
                k_pos = tl.load(sel_row_ptr + jj * ssi_k64, mask=in_sel, other=-1).to(tl.int64)
                k_ok = in_sel & (k_pos >= 0) & (k_pos < lk64)
                kp_safe = tl.where(k_ok, k_pos, 0).to(tl.int64)

                if MAIN_FP8:
                    k_fp8_row = (b * lk64 + kp_safe) * hk64 + kv_h
                    k_fp8 = tl.load(KFP8_ptr + k_fp8_row[:, None] * D + rd[None, :], mask=k_ok[:, None], other=0).to(
                        tl.float8e4nv, bitcast=True
                    )
                    k_sc = tl.load(KSC_ptr + k_fp8_row, mask=k_ok, other=0.0).to(tl.float32)
                    raw = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32)
                    s = raw * ((q_sc[:, None] * k_sc[None, :]) * scale_log2)
                else:
                    k_tile = tl.load(
                        k_bh_ptr + kp_safe[:, None] * skl64 + rd[None, :],
                        mask=k_ok[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                    s = tl.dot(q_bf16, tl.trans(k_tile), out_dtype=tl.float32) * scale_log2

                s = tl.where(k_ok[None, :], s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, axis=1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(s - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                v_tile = tl.load(
                    v_bh_ptr + kp_safe[:, None] * svl64 + rd[None, :],
                    mask=k_ok[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
                m_i = m_new
        else:
            n_sub: tl.constexpr = BLOCK_K // BN
            n_steps = n_sel * n_sub
            for step_i in range(0, n_steps):
                sel_i = (step_i // n_sub) + z64
                sub = (step_i % n_sub) + z64
                k_blk = tl.load(sel_row_ptr + sel_i * ssi_k64).to(tl.int64)
                blk_ok = k_blk >= 0
                kb_safe = tl.where(blk_ok, k_blk, 0).to(tl.int64)
                if HAS_VALID_BLKSZ:
                    bsz = tl.load(bsz_bh_ptr + kb_safe * sbs_n64, mask=blk_ok, other=0).to(tl.int64)
                else:
                    bsz = tl.full((), BLOCK_K, dtype=tl.int64)
                loc = sub * BN + tl.arange(0, BN).to(tl.int64)
                k_pos = kb_safe * BLOCK_K + loc
                k_ok = blk_ok & (loc < bsz) & (k_pos < lk64)
                kp_safe = tl.where(k_ok, k_pos, 0).to(tl.int64)

                if MAIN_FP8:
                    k_fp8_row = (b * lk64 + kp_safe) * hk64 + kv_h
                    k_fp8 = tl.load(
                        KFP8_ptr + k_fp8_row[:, None] * D + rd[None, :],
                        mask=k_ok[:, None],
                        other=0,
                    ).to(tl.float8e4nv, bitcast=True)
                    k_sc = tl.load(KSC_ptr + k_fp8_row, mask=k_ok, other=0.0).to(tl.float32)
                    raw = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32)
                    s = raw * ((q_sc[:, None] * k_sc[None, :]) * scale_log2)
                else:
                    k_tile = tl.load(
                        k_bh_ptr + kp_safe[:, None] * skl64 + rd[None, :],
                        mask=k_ok[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                    s = tl.dot(q_bf16, tl.trans(k_tile), out_dtype=tl.float32) * scale_log2

                s = tl.where(k_ok[None, :], s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, axis=1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(s - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                v_tile = tl.load(
                    v_bh_ptr + kp_safe[:, None] * svl64 + rd[None, :],
                    mask=k_ok[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile, out_dtype=tl.float32)
                m_i = m_new

        # 2) Fused unselected K-cluster virtual tokens (`k_mean, v_mean` + Bivariate TN `tail_log_bias`)
        if HAS_TAIL:
            km_bh_ptr = KMEAN_ptr + b * (skm_b + z64) + cm_h * (skm_h + z64)
            vm_bh_ptr = VMEAN_ptr + b * (svm_b + z64) + cm_h * (svm_h + z64)
            tb_row_ptr = (
                TAIL_BIAS_ptr + b * (stb_b + z64) + tb_h * (stb_h + z64) + q_blk * (stb_q + z64)
            )
            skm_n64 = skm_n + z64
            svm_n64 = svm_n + z64
            stb_n64 = stb_n + z64

            for c0 in range(0, nk_extra, 64):
                cn = c0 + tl.arange(0, 64).to(tl.int64)
                c_in = cn < nk_ex64
                bias_nat = tl.load(tb_row_ptr + cn * stb_n64, mask=c_in, other=float("-inf")).to(tl.float32)
                if tl.max(bias_nat, axis=0) > -1e29:
                    c_ok = c_in & (bias_nat > -1e29)
                    kc_tile = tl.load(
                        km_bh_ptr + cn[:, None] * skm_n64 + rd[None, :],
                        mask=c_ok[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                    sc_tail = (
                        tl.dot(q_bf16, tl.trans(kc_tile), out_dtype=tl.float32) * scale_log2
                        + (bias_nat * 1.4426950408889634)[None, :]
                    )
                    sc_tail = tl.where(c_ok[None, :], sc_tail, float("-inf"))
                    m_new = tl.maximum(m_i, tl.max(sc_tail, axis=1))
                    alpha = tl.exp2(m_i - m_new)
                    p_c = tl.exp2(sc_tail - m_new[:, None])
                    l_i = l_i * alpha + tl.sum(p_c, axis=1)
                    vc_tile = tl.load(
                        vm_bh_ptr + cn[:, None] * svm_n64 + rd[None, :],
                        mask=c_ok[:, None],
                        other=0.0,
                    ).to(tl.bfloat16)
                    acc = acc * alpha[:, None] + tl.dot(p_c.to(tl.bfloat16), vc_tile, out_dtype=tl.float32)
                    m_i = m_new

        # 3) Finalize `O_corr` and exact pre-sink natural-log `base_e_lse = LSE_sparse + ln(1 + tail_mass)`
        empty = l_i <= 0.0
        inv_l = tl.where(empty, 0.0, 1.0 / tl.maximum(l_i, 1e-38))
        o_vec = acc * inv_l[:, None]
        lse_nat = tl.where(empty, float("-inf"), (m_i + tl.log2(tl.maximum(l_i, 1e-38))) * 0.6931471805599453)

        if HAS_SINKS:
            sink_h = tl.load(SINKS_ptr + h).to(tl.float32)
            diff = tl.where(empty, -1e30, lse_nat - sink_h)
            w_sink = tl.where(empty, 0.0, tl.sigmoid(diff))
            o_vec = o_vec * w_sink[:, None]

        if HAS_OUT_INV_PERM:
            dst = tl.load(
                OUT_INV_PERM_ptr + b * (sop_b + z64) + h * (sop_h + z64) + rm * (sop_l + z64),
                mask=q_ok,
                other=-1,
            ).to(tl.int64)
            write_ok = q_ok & (dst >= 0) & (dst < lout64)
        else:
            dst = rm
            write_ok = q_ok & (dst < lout64)

        dst_safe = tl.where(write_ok, dst, 0).to(tl.int64)
        if HAS_GATE:
            g_val = tl.load(
                GATE_ptr + b * (sg_b + z64) + dst_safe * (sg_l + z64) + h * (sg_h + z64),
                mask=write_ok,
                other=0.0,
            ).to(tl.float32)
            o_vec = o_vec * tl.sigmoid(g_val)[:, None]

        tl.store(
            OUT_ptr
            + b * (so_b + z64)
            + dst_safe[:, None] * (so_l + z64)
            + h * (so_h + z64)
            + rd[None, :],
            o_vec.to(OUT_ptr.dtype.element_ty),
            mask=write_ok[:, None],
        )
        tl.store(
            LSE_ptr + b * (sl_b + z64) + h * (sl_h + z64) + dst_safe * (sl_l + z64),
            lse_nat,
            mask=write_ok,
        )


# ---------------------------------------------------------------------------
# 3. Public Python / Triton APIs (with Exact PyTorch CPU Fallbacks)
# ---------------------------------------------------------------------------


def fused_q_prototypes_fp8(
    q: Tensor,
    perm_pad: Optional[Tensor],
    valid_q: Optional[Tensor | int],
    scale: float,
    subq_mode: str = "pc",
    pc_iters: int = 1,
    *,
    workspace: Optional[SparseWorkspacePool] = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Permute `q [B, L_q, Hq, D]` into 128-aligned `qp` and emit 2-prototype FP8 Sub-Q summaries.

    Returns:
      - `qp`: `[B, L_pad, Hq, D]` (`q.dtype`) — 128-aligned permuted query tensor.
      - `qm`: `[B, Hq, nq, D]` (`float32`) — per-128-Q-block query mean.
      - `qex2`: `[B, Hq, nq, D]` (`float32`) — per-128-Q-block second moment `E[q^2]`.
      - `q_pair_fp8`: `[B, Hq, nq, 2, D]` (`float8_e4m3fn`) — 2-prototype FP8 E4M3 queries `(q_lo, q_hi)`.
      - `q_pair_scale`: `[B, Hq, nq, 2]` (`float32`) — per-prototype dequant scale with `scale` folded in.
      - `q_proto_ex2`: `[B, Hq, nq, D]` (`float32`) — `0.5 * (q_lo^2 + q_hi^2)` for Bivariate TN correlation `rho`.
    """
    if q.ndim != 4:
        raise ValueError(f"fused_q_prototypes_fp8: expected 4D q [B, L_q, Hq, D], got {tuple(q.shape)}")
    if subq_mode not in ("pc", "tour_half", "mean") or int(pc_iters) < 0:
        raise ValueError(f"fused_q_prototypes_fp8: invalid subq_mode={subq_mode!r} or pc_iters={pc_iters}")

    B, L_q, Hq, D = q.shape
    dev = q.device
    if perm_pad is None:
        L_pad = ((max(L_q, 1) + 127) // 128) * 128 if L_q > 0 else 0
    else:
        if perm_pad.ndim == 1:
            perm_pad = perm_pad.view(1, 1, -1).expand(B, Hq, -1)
        elif perm_pad.ndim == 2:
            perm_pad = perm_pad.unsqueeze(1).expand(B, Hq, -1)
        if perm_pad.ndim != 3 or perm_pad.shape[0] not in (1, B) or perm_pad.shape[1] not in (1, Hq):
            raise ValueError(
                f"fused_q_prototypes_fp8: perm_pad shape {tuple(perm_pad.shape)} incompatible with q {tuple(q.shape)}"
            )
        if perm_pad.shape[0] != B or perm_pad.shape[1] != Hq:
            perm_pad = perm_pad.expand(B, Hq, perm_pad.shape[2])
        raw_lp = perm_pad.shape[-1]
        if raw_lp % 128 != 0:
            L_pad = ((raw_lp + 127) // 128) * 128
            perm_pad = F.pad(perm_pad, (0, L_pad - raw_lp), value=-1)
        else:
            L_pad = raw_lp

    nq = L_pad // 128
    ws = workspace
    if ws is not None:
        qp = ws.get_buffer("qp", (B, L_pad, Hq, D), q.dtype)
        qm = ws.get_buffer("qm", (B, Hq, nq, D), torch.float32)
        qex2 = ws.get_buffer("qex2", (B, Hq, nq, D), torch.float32)
        q_pair_fp8 = ws.get_buffer("q_pair_fp8", (B, Hq, nq, 2, D), FP8_DTYPE)
        q_pair_scale = ws.get_buffer("q_pair_scale", (B, Hq, nq, 2), torch.float32)
        q_proto_ex2 = ws.get_buffer("q_proto_ex2", (B, Hq, nq, D), torch.float32)
    else:
        qp = torch.empty((B, L_pad, Hq, D), dtype=q.dtype, device=dev)
        qm = torch.empty((B, Hq, nq, D), dtype=torch.float32, device=dev)
        qex2 = torch.empty((B, Hq, nq, D), dtype=torch.float32, device=dev)
        q_pair_fp8 = torch.empty((B, Hq, nq, 2, D), dtype=FP8_DTYPE, device=dev)
        q_pair_scale = torch.empty((B, Hq, nq, 2), dtype=torch.float32, device=dev)
        q_proto_ex2 = torch.empty((B, Hq, nq, D), dtype=torch.float32, device=dev)

    if L_pad == 0 or nq == 0:
        return qp, qm, qex2, q_pair_fp8, q_pair_scale, q_proto_ex2

    valid_t: Optional[Tensor] = None
    if isinstance(valid_q, int):
        n_val = max(0, min(L_pad, int(valid_q)))
        valid_t = (torch.arange(L_pad, device=dev) < n_val).view(1, 1, L_pad).expand(B, Hq, L_pad)
    elif isinstance(valid_q, Tensor):
        vt = valid_q.to(device=dev, dtype=torch.bool)
        if vt.ndim == 1:
            if vt.shape[0] != L_pad:
                raise ValueError(f"fused_q_prototypes_fp8: 1D valid_q length {vt.shape[0]} != L_pad {L_pad}")
            valid_t = vt.view(1, 1, L_pad).expand(B, Hq, L_pad)
        elif vt.ndim == 3 and vt.shape[-1] == L_pad:
            valid_t = vt.expand(B, Hq, L_pad)
        else:
            raise ValueError(f"fused_q_prototypes_fp8: unsupported valid_q shape {tuple(vt.shape)}")

    if (
        triton is not None
        and _HAS_TORCH_FP8
        and q.is_cuda
        and q.stride(-1) == 1
        and (D & (D - 1)) == 0
        and int(pc_iters) <= 4
    ):
        mode_code = 0 if subq_mode == "mean" else (1 if subq_mode == "pc" else 2)
        has_perm = perm_pad is not None
        p_arg = perm_pad if has_perm else torch.empty((1, 1, 1), dtype=torch.int32, device=dev)
        has_valid = valid_t is not None
        v_arg = (
            valid_t.to(torch.uint8)
            if has_valid and valid_t is not None
            else torch.empty((1, 1, 1), dtype=torch.uint8, device=dev)
        )
        total_ctas = B * Hq * nq
        _fused_q_prototypes_fp8_kernel[(total_ctas,)](
            q,
            p_arg,
            v_arg,
            qp,
            qm,
            qex2,
            q_pair_fp8.view(torch.uint8),
            q_pair_scale,
            q_proto_ex2,
            L_q,
            L_pad,
            Hq,
            nq,
            float(scale),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            p_arg.stride(0) if has_perm else 0,
            p_arg.stride(1) if has_perm else 0,
            p_arg.stride(2) if has_perm else 0,
            v_arg.stride(0) if has_valid else 0,
            v_arg.stride(1) if has_valid else 0,
            v_arg.stride(2) if has_valid else 0,
            qp.stride(0),
            qp.stride(1),
            qp.stride(2),
            HAS_PERM=has_perm,
            HAS_VALID=has_valid,
            SUBQ_MODE=mode_code,
            PC_ITERS=int(pc_iters) if mode_code == 1 else 0,
            SUB=32,
            D=D,
            num_warps=4,
        )
        return qp, qm, qex2, q_pair_fp8, q_pair_scale, q_proto_ex2

    # Exact PyTorch CPU / non-Triton fallback
    if perm_pad is None:
        ar = torch.arange(L_pad, device=dev, dtype=torch.long)
        perm_eff = torch.where(ar < L_q, ar, torch.full_like(ar, -1)).view(1, 1, L_pad).expand(B, Hq, L_pad)
    else:
        perm_eff = perm_pad.to(device=dev, dtype=torch.long)

    valid_mask = (perm_eff >= 0) & (perm_eff < L_q)
    if valid_t is not None:
        valid_mask = valid_mask & valid_t

    if L_q > 0:
        src_safe = perm_eff.clamp(0, max(L_q - 1, 0)).unsqueeze(-1).expand(B, Hq, L_pad, D)
        gathered = torch.gather(q.transpose(1, 2), 2, src_safe)
        gathered = torch.where(valid_mask.unsqueeze(-1), gathered, torch.zeros_like(gathered))
    else:
        gathered = torch.zeros((B, Hq, L_pad, D), dtype=q.dtype, device=dev)
    qp.copy_(gathered.transpose(1, 2))

    qf = gathered.float().view(B, Hq, nq, 128, D)
    vm = valid_mask.view(B, Hq, nq, 128)
    qv = vm.unsqueeze(-1).float()
    cnt = qv.sum(dim=3, keepdim=True).clamp(min=1.0)
    mu = (qf * qv).sum(dim=3, keepdim=True) / cnt
    mu_sq = mu.squeeze(3)
    qm.copy_(mu_sq)
    qex2.copy_(((qf * qf) * qv).sum(dim=3) / cnt.squeeze(3))

    c_lo = qv[:, :, :, :64].sum(dim=3)
    c_hi = qv[:, :, :, 64:].sum(dim=3)
    half_lo = torch.where(c_lo > 0, (qf[:, :, :, :64] * qv[:, :, :, :64]).sum(dim=3) / c_lo.clamp(min=1.0), mu_sq)
    half_hi = torch.where(c_hi > 0, (qf[:, :, :, 64:] * qv[:, :, :, 64:]).sum(dim=3) / c_hi.clamp(min=1.0), mu_sq)

    if subq_mode == "mean":
        q_lo_f, q_hi_f = mu_sq, mu_sq
    elif subq_mode == "tour_half":
        q_lo_f, q_hi_f = half_lo, half_hi
    else:
        dq = (qf - mu) * qv
        u = half_lo - half_hi
        u = u / (u.norm(dim=-1, keepdim=True) + 1e-8)
        for _ in range(int(pc_iters)):
            proj = torch.einsum("bhncd,bhnd->bhnc", dq, u)
            unew = torch.einsum("bhncd,bhnc->bhnd", dq, proj)
            unorm = unew.norm(dim=-1, keepdim=True)
            u = torch.where(unorm > 1e-8, unew / unorm.clamp(min=1e-8), u)
        proj = torch.einsum("bhncd,bhnd->bhnc", dq, u)
        m_hi = (proj >= 0.0) & vm
        m_lo = (proj < 0.0) & vm
        p_chi = m_hi.float().sum(dim=3, keepdim=True)
        p_clo = m_lo.float().sum(dim=3, keepdim=True)
        q_hi_f = torch.where(p_chi > 0, (qf * m_hi.unsqueeze(-1)).sum(dim=3) / p_chi.clamp(min=1.0), mu_sq)
        q_lo_f = torch.where(p_clo > 0, (qf * m_lo.unsqueeze(-1)).sum(dim=3) / p_clo.clamp(min=1.0), mu_sq)

    q_lo_cast = q_lo_f.to(q.dtype).float()
    q_hi_cast = q_hi_f.to(q.dtype).float()
    q_proto_ex2.copy_(0.5 * (q_lo_cast.square() + q_hi_cast.square()))

    q_pair_f = torch.stack((q_lo_cast, q_hi_cast), dim=3)  # [B, Hq, nq, 2, D]
    qf8, qsc = _quantize_fp8_rows_torch(q_pair_f, scale_mult=float(scale))
    q_pair_fp8.copy_(qf8)
    q_pair_scale.copy_(qsc)
    return qp, qm, qex2, q_pair_fp8, q_pair_scale, q_proto_ex2


def fused_k_block_stats_fp8(
    kp: Tensor,
    vp: Tensor,
    valid_blk_sz: Optional[Tensor],
    *,
    block_k: int = 128,
    workspace: Optional[SparseWorkspacePool] = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute per-128-K-block summaries in 1 fused pass over `(kp, vp) [B, Lk, Hk, D]`.

    Returns:
      - `k_mean`: `[B, Hk, nk, D]` (`float32`) — per-K-block centroid mean.
      - `v_mean`: `[B, Hk, nk, D]` (`float32`) — per-K-block value mean.
      - `k_var`: `[B, Hk, nk, D]` (`float32`) — per-K-block variance `Var(k)`.
      - `k_blk_fp8`: `[B, Hk, nk, D]` (`float8_e4m3fn`) — FP8 E4M3 quantized `k_mean`.
      - `k_blk_scale`: `[B, Hk, nk]` (`float32`) — FP8 E4M3 dequant scale for `k_blk_fp8`.
      - `v_res_lognorm`: `[B, Hk, nk]` (`float32`) — centered per-K-block mean `log||v - v_mean||_2`.
      - `head_log_vnorm`: `[B, Hk]` (`float32`) — per-KV-head mean `log||v||_2` for Cross-Head KKT calibration.
    """
    if kp.ndim != 4 or vp.ndim != 4 or kp.shape != vp.shape:
        raise ValueError(f"fused_k_block_stats_fp8: expected matching 4D kp/vp, got {tuple(kp.shape)} vs {tuple(vp.shape)}")
    if block_k <= 0 or (block_k % 32 != 0 and kp.is_cuda):
        raise ValueError(f"fused_k_block_stats_fp8: invalid block_k={block_k}")

    B, Lk, Hk, D = kp.shape
    dev = kp.device
    nk = (Lk + block_k - 1) // block_k

    if valid_blk_sz is None:
        ar_blk = torch.arange(nk, device=dev, dtype=torch.int32)
        bsz_t = (Lk - ar_blk * block_k).clamp(0, block_k).view(1, 1, nk).expand(B, Hk, nk)
    else:
        bsz_in = valid_blk_sz.to(device=dev, dtype=torch.int32)
        if bsz_in.ndim == 1:
            if bsz_in.shape[0] != nk:
                raise ValueError(f"fused_k_block_stats_fp8: valid_blk_sz length {bsz_in.shape[0]} != nk {nk}")
            bsz_t = bsz_in.view(1, 1, nk).expand(B, Hk, nk)
        elif bsz_in.ndim == 3 and bsz_in.shape[2] == nk:
            bsz_t = bsz_in.expand(B, Hk, nk)
        else:
            raise ValueError(f"fused_k_block_stats_fp8: incompatible valid_blk_sz shape {tuple(bsz_in.shape)}")

    ws = workspace
    if ws is not None:
        k_mean = ws.get_buffer("k_mean", (B, Hk, nk, D), torch.float32)
        v_mean = ws.get_buffer("v_mean", (B, Hk, nk, D), torch.float32)
        k_var = ws.get_buffer("k_var", (B, Hk, nk, D), torch.float32)
        k_blk_fp8 = ws.get_buffer("k_blk_fp8", (B, Hk, nk, D), FP8_DTYPE)
        k_blk_scale = ws.get_buffer("k_blk_scale", (B, Hk, nk), torch.float32)
        v_res_lognorm = ws.get_buffer("v_res_lognorm", (B, Hk, nk), torch.float32)
        head_log_vnorm = ws.get_buffer("head_log_vnorm", (B, Hk), torch.float32)
    else:
        k_mean = torch.empty((B, Hk, nk, D), dtype=torch.float32, device=dev)
        v_mean = torch.empty((B, Hk, nk, D), dtype=torch.float32, device=dev)
        k_var = torch.empty((B, Hk, nk, D), dtype=torch.float32, device=dev)
        k_blk_fp8 = torch.empty((B, Hk, nk, D), dtype=FP8_DTYPE, device=dev)
        k_blk_scale = torch.empty((B, Hk, nk), dtype=torch.float32, device=dev)
        v_res_lognorm = torch.empty((B, Hk, nk), dtype=torch.float32, device=dev)
        head_log_vnorm = torch.empty((B, Hk), dtype=torch.float32, device=dev)

    if nk == 0 or Lk == 0:
        head_log_vnorm.zero_()
        return k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_lognorm, head_log_vnorm

    if (
        triton is not None
        and _HAS_TORCH_FP8
        and kp.is_cuda
        and kp.stride(-1) == 1
        and vp.stride(-1) == 1
        and (D & (D - 1)) == 0
        and (block_k % 32 == 0)
    ):
        vn_blk_sum = (
            ws.get_buffer("vn_blk_sum", (B, Hk, nk), torch.float32)
            if ws is not None
            else torch.empty((B, Hk, nk), dtype=torch.float32, device=dev)
        )
        eff_bsz_buf = (
            ws.get_buffer("eff_bsz_buf", (B, Hk, nk), torch.int32)
            if ws is not None
            else torch.empty((B, Hk, nk), dtype=torch.int32, device=dev)
        )
        _fused_kv_block_stats_fp8_kernel[(B * Hk * nk,)](
            kp,
            vp,
            bsz_t,
            k_mean,
            v_mean,
            k_var,
            k_blk_fp8.view(torch.uint8),
            k_blk_scale,
            v_res_lognorm,
            vn_blk_sum,
            eff_bsz_buf,
            Lk,
            Hk,
            nk,
            kp.stride(0),
            kp.stride(1),
            kp.stride(2),
            vp.stride(0),
            vp.stride(1),
            vp.stride(2),
            bsz_t.stride(0),
            bsz_t.stride(1),
            bsz_t.stride(2),
            BLOCK_K=block_k,
            SUB=32,
            D=D,
            num_warps=4,
        )
        _finalize_kv_vnorm_center_kernel[(B * Hk,)](
            v_res_lognorm,
            vn_blk_sum,
            eff_bsz_buf,
            head_log_vnorm,
            nk,
            BLOCK_NK=min(1024, triton.next_power_of_2(max(nk, 16))),
            num_warps=4,
        )
        return k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_lognorm, head_log_vnorm

    # Exact PyTorch CPU / non-Triton fallback
    Lk_pad = nk * block_k
    pad_len = Lk_pad - Lk
    kp_hm = kp.permute(0, 2, 1, 3)  # [B, Hk, Lk, D]
    vp_hm = vp.permute(0, 2, 1, 3)
    if pad_len > 0:
        kp_p = F.pad(kp_hm, (0, 0, 0, pad_len), value=0.0)
        vp_p = F.pad(vp_hm, (0, 0, 0, pad_len), value=0.0)
    else:
        kp_p, vp_p = kp_hm, vp_hm

    kp_b = kp_p.float().view(B, Hk, nk, block_k, D)
    vp_b = vp_p.float().view(B, Hk, nk, block_k, D)

    ar_blk = torch.arange(nk, device=dev, dtype=torch.int32).view(1, 1, nk)
    rem_lk = (Lk - ar_blk * block_k).clamp(0, block_k)
    eff_bsz = torch.minimum(bsz_t.clamp(min=0), rem_lk)  # [B, Hk, nk]

    loc_ar = torch.arange(block_k, device=dev, dtype=torch.int32).view(1, 1, 1, block_k)
    valid_tok = loc_ar < eff_bsz.unsqueeze(-1)  # [B, Hk, nk, block_k]
    vt_f = valid_tok.unsqueeze(-1).float()
    denom = eff_bsz.float().clamp(min=1.0).unsqueeze(-1)
    non_empty = (eff_bsz > 0).unsqueeze(-1)

    km_val = torch.where(non_empty, (kp_b * vt_f).sum(dim=3) / denom, torch.zeros((B, Hk, nk, D), device=dev))
    vm_val = torch.where(non_empty, (vp_b * vt_f).sum(dim=3) / denom, torch.zeros((B, Hk, nk, D), device=dev))
    kv_val = torch.where(
        non_empty,
        ((kp_b.square() * vt_f).sum(dim=3) / denom - km_val.square()).clamp(min=0.0),
        torch.zeros((B, Hk, nk, D), device=dev),
    )
    k_mean.copy_(km_val)
    v_mean.copy_(vm_val)
    k_var.copy_(kv_val)

    kf8, ksc = _quantize_fp8_rows_torch(km_val, scale_mult=1.0)
    kf8 = torch.where(non_empty, kf8, torch.zeros_like(kf8))
    ksc = torch.where(eff_bsz > 0, ksc, torch.zeros_like(ksc))
    k_blk_fp8.copy_(kf8)
    k_blk_scale.copy_(ksc)

    v_norm_tok = vp_b.norm(dim=-1).clamp(min=1e-6).log()
    vn_sum = (v_norm_tok * valid_tok.float()).sum(dim=(2, 3))
    tot_tok = eff_bsz.float().sum(dim=-1)
    head_log_vnorm.copy_(torch.where(tot_tok > 0, vn_sum / tot_tok.clamp(min=1.0), torch.zeros_like(tot_tok)))

    v_diff_tok = (vp_b - vm_val.unsqueeze(3)).norm(dim=-1).clamp(min=1e-6).log()
    vr_raw = torch.where(
        eff_bsz > 0,
        (v_diff_tok * valid_tok.float()).sum(dim=3) / eff_bsz.float().clamp(min=1.0),
        torch.zeros((B, Hk, nk), device=dev),
    )
    pos_blks = (eff_bsz > 0).float()
    n_pos_blks = pos_blks.sum(dim=-1, keepdim=True)
    vr_mean = torch.where(n_pos_blks > 0, (vr_raw * pos_blks).sum(dim=-1, keepdim=True) / n_pos_blks.clamp(min=1.0), 0.0)
    v_res_lognorm.copy_(torch.where(eff_bsz > 0, vr_raw - vr_mean, torch.zeros_like(vr_raw)))

    return k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_lognorm, head_log_vnorm


def score_subq_2proto_fp8(
    q_pair_fp8: Tensor,
    q_pair_scale: Tensor,
    k_blk_fp8: Tensor,
    k_blk_scale: Tensor,
    valid_blk_sz: Tensor,
    v_res_bias: Optional[Tensor] = None,
    beta_kbias: float = 0.0,
    *,
    share_gqa_router: bool = False,
    combine: str = "logaddexp",
    normalize_lse: bool = True,
    return_lse: bool = False,
    out_dtype: torch.dtype = torch.float32,
    workspace: Optional[SparseWorkspacePool] = None,
    out_scores: Optional[Tensor] = None,
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    """FP8 `E4M3` Tensor Core 2-prototype Sub-Q block/cluster scorer (`max` / `logaddexp` with exact `lse_delta`).

    Supports:
      - Native 8:1 GQA (`Hk` divides `Hq`, zero KV expansion).
      - `share_gqa_router=True`: pools the `Hq // Hk` Q-head prototype pairs per KV group before scoring,
        producing `[B, Hk, nq, nk]` (`8x` fewer score rows and `8x` fewer GEMM FLOPs).
      - Both 5D `q_pair_fp8 [B, Hq, nq, 2, D]` (`q_pair_scale [B, Hq, nq, 2]`) and 4D `[B, Hq, 2 * nq, D]`.
    """
    if combine not in ("logaddexp", "max"):
        raise ValueError(f"score_subq_2proto_fp8: combine must be 'logaddexp' or 'max', got {combine!r}")
    if q_pair_fp8.ndim == 5:
        B, Hq, nq, two, D = q_pair_fp8.shape
        if two != 2 or q_pair_scale.shape != (B, Hq, nq, 2):
            raise ValueError("score_subq_2proto_fp8: expected q_pair_fp8 [B, Hq, nq, 2, D] and scale [B, Hq, nq, 2]")
    elif q_pair_fp8.ndim == 4 and (q_pair_fp8.shape[2] % 2 == 0):
        B, Hq, nq2, D = q_pair_fp8.shape
        nq = nq2 // 2
        if q_pair_scale.shape != (B, Hq, nq2):
            raise ValueError("score_subq_2proto_fp8: expected q_pair_scale [B, Hq, 2*nq]")
        q_pair_fp8 = q_pair_fp8.view(B, Hq, nq, 2, D)
        q_pair_scale = q_pair_scale.view(B, Hq, nq, 2)
    else:
        raise ValueError(f"score_subq_2proto_fp8: unsupported q_pair_fp8 shape {tuple(q_pair_fp8.shape)}")

    if k_blk_fp8.ndim != 4 or k_blk_fp8.shape[0] != B or k_blk_fp8.shape[3] != D:
        raise ValueError(f"score_subq_2proto_fp8: incompatible k_blk_fp8 shape {tuple(k_blk_fp8.shape)}")
    _, Hk, nk, _ = k_blk_fp8.shape
    if k_blk_scale.shape != (B, Hk, nk):
        raise ValueError(f"score_subq_2proto_fp8: expected k_blk_scale {(B, Hk, nk)}, got {tuple(k_blk_scale.shape)}")

    gqa = _gqa_ratio(Hq, Hk, "score_subq_2proto_fp8")
    dev = q_pair_fp8.device

    bsz_in = valid_blk_sz.to(device=dev, dtype=torch.int32)
    if bsz_in.ndim == 1:
        if bsz_in.shape[0] != nk:
            raise ValueError(f"score_subq_2proto_fp8: valid_blk_sz length {bsz_in.shape[0]} != nk {nk}")
        bsz_t = bsz_in.view(1, 1, nk).expand(B, Hk, nk)
    elif bsz_in.ndim == 3 and bsz_in.shape[2] == nk:
        bsz_t = bsz_in.expand(B, Hk, nk)
    else:
        raise ValueError(f"score_subq_2proto_fp8: incompatible valid_blk_sz shape {tuple(bsz_in.shape)}")

    has_vres = (v_res_bias is not None) and (float(beta_kbias) != 0.0)
    if has_vres and v_res_bias is not None:
        if v_res_bias.shape != (B, Hk, nk):
            raise ValueError(f"score_subq_2proto_fp8: expected v_res_bias {(B, Hk, nk)}, got {tuple(v_res_bias.shape)}")

    H_out = Hk if (share_gqa_router and gqa > 1) else Hq
    eff_gqa = 1 if (share_gqa_router and gqa > 1) else gqa

    if out_scores is not None:
        if out_scores.shape != (B, H_out, nq, nk):
            raise ValueError(f"score_subq_2proto_fp8: out_scores shape {tuple(out_scores.shape)} != {(B, H_out, nq, nk)}")
        scores = out_scores
    elif workspace is not None:
        req_bytes = max(1, B * H_out * nq * nk) * _elem_size(out_dtype)
        if req_bytes <= workspace.max_score_slab_bytes:
            scores = workspace.get_buffer("subq_scores", (B, H_out, nq, nk), out_dtype)
        else:
            scores = torch.empty((B, H_out, nq, nk), dtype=out_dtype, device=dev)
    else:
        scores = torch.empty((B, H_out, nq, nk), dtype=out_dtype, device=dev)

    lse0_out = torch.empty((B, H_out, nq), dtype=torch.float32, device=dev) if return_lse else None
    dlse_out = torch.empty((B, H_out, nq), dtype=torch.float32, device=dev) if return_lse else None

    if nq == 0 or nk == 0:
        return (scores, lse0_out, dlse_out) if return_lse and lse0_out is not None and dlse_out is not None else scores

    if (
        triton is not None
        and _HAS_TORCH_FP8
        and q_pair_fp8.is_cuda
        and (D & (D - 1)) == 0
        and q_pair_fp8.dtype == torch.float8_e4m3fn
        and k_blk_fp8.dtype == torch.float8_e4m3fn
    ):
        qf_c = q_pair_fp8.contiguous()
        qs_c = q_pair_scale.contiguous()
        kf_c = k_blk_fp8.contiguous()
        ks_c = k_blk_scale.contiguous()

        if share_gqa_router and gqa > 1:
            if workspace is not None:
                qf_use = workspace.get_buffer("q_pair_fp8_gqa", (B, Hk, nq, 2, D), torch.float8_e4m3fn)
                qs_use = workspace.get_buffer("q_pair_sc_gqa", (B, Hk, nq, 2), torch.float32)
            else:
                qf_use = torch.empty((B, Hk, nq, 2, D), dtype=torch.float8_e4m3fn, device=dev)
                qs_use = torch.empty((B, Hk, nq, 2), dtype=torch.float32, device=dev)
            _pool_gqa_q_pair_fp8_kernel[(B * Hk * nq * 2,)](
                qf_c.view(torch.uint8), qs_c, qf_use.view(torch.uint8), qs_use, Hk, nq * 2, GQA=gqa, D=D, num_warps=2
            )
        else:
            qf_use, qs_use = qf_c, qs_c

        vres_arg = (
            v_res_bias.contiguous()
            if (has_vres and v_res_bias is not None)
            else torch.empty((1,), dtype=torch.float32, device=dev)
        )
        dummy_lse = torch.empty((1,), dtype=torch.float32, device=dev)
        BQ = 32
        BN = 64
        n_q_tiles = triton.cdiv(nq, BQ)
        _score_subq_2proto_fp8_kernel[(B * H_out * n_q_tiles,)](
            qf_use.view(torch.uint8),
            qs_use,
            kf_c.view(torch.uint8),
            ks_c,
            bsz_t,
            vres_arg,
            scores,
            lse0_out if (return_lse and lse0_out is not None) else dummy_lse,
            dlse_out if (return_lse and dlse_out is not None) else dummy_lse,
            H_out,
            Hk,
            nq,
            0,
            nq,
            nk,
            float(beta_kbias),
            bsz_t.stride(0),
            bsz_t.stride(1),
            bsz_t.stride(2),
            GQA=eff_gqa,
            HAS_VRES=has_vres,
            NORMALIZE_LSE=bool(normalize_lse),
            USE_MAX_COMBINE=(combine == "max"),
            STORE_LSE=bool(return_lse),
            BQ=BQ,
            BN=BN,
            D=D,
            num_warps=4,
            num_stages=2,
        )
        if return_lse and lse0_out is not None and dlse_out is not None:
            return scores, lse0_out, dlse_out
        return scores

    # Exact PyTorch CPU / non-Triton fallback (chunked along Q-blocks to respect memory cap)
    qf_deq = q_pair_fp8.to(torch.float32) * q_pair_scale.to(torch.float32).unsqueeze(-1)
    if share_gqa_router and gqa > 1:
        qf_grp = qf_deq.view(B, Hk, gqa, nq, 2, D).mean(dim=2)
        qf8_g, qsc_g = _quantize_fp8_rows_torch(qf_grp, scale_mult=1.0)
        q_eff = qf8_g.to(torch.float32) * qsc_g.unsqueeze(-1)  # [B, Hk, nq, 2, D]
    else:
        q_eff = qf_deq  # [B, H_out, nq, 2, D]

    k_eff = k_blk_fp8.to(torch.float32) * k_blk_scale.to(torch.float32).unsqueeze(-1)  # [B, Hk, nk, D]
    k_valid = bsz_t > 0  # [B, Hk, nk]
    log_sz = torch.where(k_valid, bsz_t.float().clamp(min=1.0).log(), torch.full((B, Hk, nk), float("-inf"), device=dev))

    q_chunk = (
        workspace.recommended_q_chunk(B, H_out, nq, nk, elem_bytes=4)
        if workspace is not None
        else max(1, min(nq, DEFAULT_MAX_SCORE_SLAB_BYTES // max(1, B * H_out * nk * 4)))
    )

    for q0 in range(0, nq, q_chunk):
        q1 = min(nq, q0 + q_chunk)
        qc = q1 - q0
        q_slice = q_eff[:, :, q0:q1]  # [B, H_out, qc, 2, D]
        if eff_gqa == 1:
            raw = torch.matmul(q_slice.reshape(B, Hk, qc * 2, D), k_eff.transpose(-1, -2)).view(B, Hk, qc, 2, nk)
            s_both = raw + log_sz.unsqueeze(2).unsqueeze(3)
            s_both = s_both.masked_fill(~k_valid.unsqueeze(2).unsqueeze(3), float("-inf"))
        else:
            raw = torch.matmul(q_slice.reshape(B, Hk, eff_gqa * qc * 2, D), k_eff.transpose(-1, -2)).view(
                B, Hk, eff_gqa, qc, 2, nk
            )
            s_both = raw + log_sz.view(B, Hk, 1, 1, 1, nk)
            s_both = s_both.masked_fill(~k_valid.view(B, Hk, 1, 1, 1, nk), float("-inf"))
            s_both = s_both.reshape(B, H_out, qc, 2, nk)

        s0 = s_both[:, :, :, 0, :]
        s1 = s_both[:, :, :, 1, :]
        l0 = torch.logsumexp(s0, dim=-1)
        l1 = torch.logsumexp(s1, dim=-1)
        l0_safe = torch.where(torch.isfinite(l0), l0, torch.zeros_like(l0))
        l1_safe = torch.where(torch.isfinite(l1), l1, torch.zeros_like(l1))
        dl = l0_safe - l1_safe

        if return_lse and lse0_out is not None and dlse_out is not None:
            lse0_out[:, :, q0:q1].copy_(l0_safe)
            dlse_out[:, :, q0:q1].copy_(dl)

        if normalize_lse:
            a = s0 - l0_safe.unsqueeze(-1)
            b_l = s1 - l1_safe.unsqueeze(-1)
        else:
            a = s0
            b_l = s1 + dl.unsqueeze(-1)

        comb = torch.maximum(a, b_l) if combine == "max" else torch.logaddexp(a, b_l)
        if has_vres and v_res_bias is not None:
            if eff_gqa == 1:
                comb = comb + float(beta_kbias) * v_res_bias.unsqueeze(2)
            else:
                comb = (
                    comb.view(B, Hk, eff_gqa, qc, nk) + float(beta_kbias) * v_res_bias.view(B, Hk, 1, 1, nk)
                ).reshape(B, H_out, qc, nk)

        if eff_gqa == 1:
            comb = comb.masked_fill(~k_valid.unsqueeze(2), float("-inf"))
        else:
            comb = comb.view(B, Hk, eff_gqa, qc, nk).masked_fill(~k_valid.view(B, Hk, 1, 1, nk), float("-inf")).reshape(
                B, H_out, qc, nk
            )
        scores[:, :, q0:q1].copy_(comb.to(out_dtype))

    if return_lse and lse0_out is not None and dlse_out is not None:
        return scores, lse0_out, dlse_out
    return scores


def compute_bivar_tn_tail_log_bias(
    unselected_count: Tensor,
    valid_blk_sz: Tensor,
    qex2: Tensor,
    k_var: Tensor,
    scale: float,
    *,
    q_proto_ex2: Optional[Tensor] = None,
    tn_c_sig: float = 1.0,
    tn_rho: float = 1.0,
    alpha: float = 1.0,
    tn_sig2_cap: float = 8.0,
    qm: Optional[Tensor] = None,
    k_mean: Optional[Tensor] = None,
    th_raw: Optional[Tensor] = None,
    workspace: Optional[SparseWorkspacePool] = None,
) -> Tensor:
    """Compute Bivariate Truncated-Normal MGF `tail_log_bias [B, Hq, nq, nk]` (`fp32`, natural-log mass).

    Supports native 8:1 GQA (`Hk` divides `Hq`, zero KV expansion) and Q-tile-chunked moment products so
    intermediate `J = qex2 @ k_var^T` and `Jp = q_proto_ex2 @ k_var^T` never blow up VRAM at `L = 227,300`.
    """
    if not (alpha > 0.0 and math.isfinite(alpha)):
        raise ValueError(f"compute_bivar_tn_tail_log_bias: alpha must be > 0, got {alpha}")
    if not (0.0 <= float(tn_rho) <= 1.0):
        raise ValueError(f"compute_bivar_tn_tail_log_bias: tn_rho must be in [0, 1], got {tn_rho}")
    if qex2.ndim != 4 or k_var.ndim != 4:
        raise ValueError("compute_bivar_tn_tail_log_bias: expected 4D qex2 [B,Hq,nq,D] and k_var [B,Hk,nk,D]")

    B, Hq, nq, D = qex2.shape
    Bk, Hk, nk, Dk = k_var.shape
    if Bk != B or Dk != D:
        raise ValueError("compute_bivar_tn_tail_log_bias: incompatible batch/head_dim in qex2 vs k_var")
    gqa = _gqa_ratio(Hq, Hk, "compute_bivar_tn_tail_log_bias")
    dev = qex2.device

    if unselected_count.ndim != 4 or unselected_count.shape[0] != B or unselected_count.shape[2:] != (nq, nk):
        raise ValueError(
            f"compute_bivar_tn_tail_log_bias: unexpected unselected_count shape {tuple(unselected_count.shape)}"
        )
    if unselected_count.shape[1] == Hq:
        unsel_hq = unselected_count
    elif unselected_count.shape[1] == Hk:
        unsel_hq = unselected_count.unsqueeze(2).expand(B, Hk, gqa, nq, nk).reshape(B, Hq, nq, nk)
    else:
        raise ValueError("compute_bivar_tn_tail_log_bias: unselected_count head dim must be Hq or Hk")

    bsz_in = valid_blk_sz.to(device=dev, dtype=torch.int32)
    if bsz_in.ndim == 1 and bsz_in.shape[0] == nk:
        bsz_t = bsz_in.view(1, 1, nk).expand(B, Hk, nk)
    elif bsz_in.ndim == 3 and bsz_in.shape[2] == nk:
        bsz_t = bsz_in.expand(B, Hk, nk)
    else:
        raise ValueError(f"compute_bivar_tn_tail_log_bias: incompatible valid_blk_sz shape {tuple(bsz_in.shape)}")

    has_rho_q = q_proto_ex2 is not None
    if has_rho_q and q_proto_ex2 is not None and q_proto_ex2.shape != qex2.shape:
        raise ValueError("compute_bivar_tn_tail_log_bias: q_proto_ex2 must match qex2 shape")

    has_th = (qm is not None) or (k_mean is not None) or (th_raw is not None)
    if has_th and not (qm is not None and k_mean is not None and th_raw is not None):
        raise ValueError("compute_bivar_tn_tail_log_bias: qm, k_mean, and th_raw must be provided together")

    out = torch.empty((B, Hq, nq, nk), dtype=torch.float32, device=dev)
    if nq == 0 or nk == 0:
        return out

    q_chunk = (
        workspace.recommended_q_chunk(B, Hq, nq, nk, elem_bytes=4)
        if workspace is not None
        else max(1, min(nq, DEFAULT_MAX_SCORE_SLAB_BYTES // max(1, B * Hq * nk * 4)))
    )

    log_alpha = math.log(float(alpha))
    c_sig_s2 = float(tn_c_sig) * float(scale) * float(scale)
    kvar_f = k_var.float()
    km_f = k_mean.float() if (has_th and k_mean is not None) else None

    for q0 in range(0, nq, q_chunk):
        q1 = min(nq, q0 + q_chunk)
        qc = q1 - q0

        qex2_c = qex2[:, :, q0:q1].float()
        if gqa == 1:
            j_c = torch.matmul(qex2_c, kvar_f.transpose(-1, -2)).contiguous()
        else:
            j_c = torch.matmul(qex2_c.reshape(B, Hk, gqa * qc, D), kvar_f.transpose(-1, -2)).reshape(
                B, Hq, qc, nk
            ).contiguous()

        if has_rho_q and q_proto_ex2 is not None:
            qpex2_c = q_proto_ex2[:, :, q0:q1].float()
            if gqa == 1:
                jp_c = torch.matmul(qpex2_c, kvar_f.transpose(-1, -2)).contiguous()
            else:
                jp_c = torch.matmul(qpex2_c.reshape(B, Hk, gqa * qc, D), kvar_f.transpose(-1, -2)).reshape(
                    B, Hq, qc, nk
                ).contiguous()
        else:
            jp_c = None

        if has_th and qm is not None and km_f is not None and th_raw is not None:
            qm_c = qm[:, :, q0:q1].float()
            if gqa == 1:
                mu_c = (torch.matmul(qm_c, km_f.transpose(-1, -2)) * float(scale)).contiguous()
            else:
                mu_c = (
                    torch.matmul(qm_c.reshape(B, Hk, gqa * qc, D), km_f.transpose(-1, -2)).reshape(B, Hq, qc, nk)
                    * float(scale)
                ).contiguous()
            th_c = th_raw[:, :, q0:q1].float().contiguous()
        else:
            mu_c = None
            th_c = None

        if triton is not None and out.is_cuda:
            out_chunk = (
                workspace.get_buffer("tn_out_chunk", (B, Hq, qc, nk), torch.float32)
                if workspace is not None
                else torch.empty((B, Hq, qc, nk), dtype=torch.float32, device=dev)
            )
            n_tot = B * Hq * qc * nk
            _bivar_tn_tail_bias_flat_kernel[(triton.cdiv(n_tot, 1024),)](
                unsel_hq,
                bsz_t,
                j_c,
                jp_c if jp_c is not None else j_c,
                mu_c if mu_c is not None else j_c,
                th_c if th_c is not None else j_c,
                out_chunk,
                n_tot,
                Hq,
                Hk,
                qc,
                q0,
                nk,
                c_sig_s2,
                log_alpha,
                float(tn_sig2_cap),
                float(tn_rho),
                unsel_hq.stride(0),
                unsel_hq.stride(1),
                unsel_hq.stride(2),
                unsel_hq.stride(3),
                bsz_t.stride(0),
                bsz_t.stride(1),
                bsz_t.stride(2),
                HAS_RHO_Q=has_rho_q,
                HAS_TH=has_th,
                BLOCK=1024,
                num_warps=4,
            )
            out[:, :, q0:q1].copy_(out_chunk)
        else:
            rem_c = unsel_hq[:, :, q0:q1].float()
            if gqa == 1:
                bsz_hq = bsz_t.float().unsqueeze(2).expand(B, Hq, qc, nk)
            else:
                bsz_hq = bsz_t.float().view(B, Hk, 1, 1, nk).expand(B, Hk, gqa, qc, nk).reshape(B, Hq, qc, nk)
            active = (rem_c > 0.5) & (bsz_hq > 0.5)
            bsz_safe = bsz_hq.clamp(min=1.0)
            p = (rem_c / bsz_safe).clamp(1e-6, 1.0)

            j_cl = j_c.clamp(min=0.0)
            sig2 = (c_sig_s2 * j_cl).clamp(max=float(tn_sig2_cap))
            sig = sig2.sqrt()

            if has_rho_q and jp_c is not None:
                rho = (jp_c.clamp(min=0.0) / j_cl.clamp(min=1e-8)).clamp(0.0, 1.0).sqrt() * float(tn_rho)
            else:
                rho = float(tn_rho)

            is_full = p >= 0.999999
            z_p = math.sqrt(2.0) * torch.erfinv((2.0 * p.clamp(max=0.999999) - 1.0).clamp(-0.999999, 0.999999))
            if has_th and mu_c is not None and th_c is not None:
                z_th = (th_c.unsqueeze(-1) - mu_c) / sig.clamp(min=1e-6)
                z = torch.where(is_full, z_th, torch.minimum(z_p, z_th))
            else:
                z = z_p

            x = z - rho * sig
            cdf_x = torch.special.ndtr(x.clamp(min=-5.0)).clamp(min=1e-30)
            lp_exact = torch.log(cdf_x)
            lp_asymp = -0.5 * x * x - torch.log((-x).clamp(min=1.0)) - 0.5 * math.log(2.0 * math.pi)
            log_phi = torch.where(x > -5.0, lp_exact, lp_asymp)
            if not has_th:
                log_phi = torch.where(is_full, torch.zeros_like(log_phi), log_phi)

            val = torch.where(
                active,
                torch.log(bsz_safe) + log_alpha + 0.5 * sig2 + log_phi,
                torch.full_like(rem_c, float("-inf")),
            )
            out[:, :, q0:q1].copy_(val)

    return out


def select_blocks_floored_kkt(
    scores: Tensor,
    valid_blk_sz: Tensor,
    density: float,
    *,
    cross_head: bool = True,
    head_log_vnorm: Optional[Tensor] = None,
    d_head_min: float = 0.18,
    d_cap_max: float = 0.85,
    keep_first: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Floored KKT global/cross-head block selector returning `(sel_block_idx, sel_block_cnt, unselected_count)`.

    Enforces `d_head_min` floor + optional `head_log_vnorm` cross-head calibration to prevent low-norm head starvation.
    """
    if scores.ndim != 4:
        raise ValueError(f"select_blocks_floored_kkt: expected 4D scores [B, H, nq, nk], got {tuple(scores.shape)}")
    B, H, nq, nk = scores.shape
    dev = scores.device
    d_val = max(0.0, min(1.0, float(density)))

    bsz_in = valid_blk_sz.to(device=dev, dtype=torch.int32)
    if bsz_in.ndim == 1 and bsz_in.shape[0] == nk:
        bsz_h = bsz_in.view(1, 1, nk).expand(B, H, nk)
    elif bsz_in.ndim == 3 and bsz_in.shape[2] == nk:
        if bsz_in.shape[1] == H:
            bsz_h = bsz_in.expand(B, H, nk)
        else:
            gqa = _gqa_ratio(H, bsz_in.shape[1], "select_blocks_floored_kkt")
            bsz_h = bsz_in.unsqueeze(2).expand(B, bsz_in.shape[1], gqa, nk).reshape(B, H, nk)
    else:
        raise ValueError(f"select_blocks_floored_kkt: incompatible valid_blk_sz shape {tuple(bsz_in.shape)}")

    if nk == 0 or nq == 0:
        return (
            torch.empty((B, H, nq, 0), dtype=torch.int32, device=dev),
            torch.zeros((B, H, nq), dtype=torch.int32, device=dev),
            torch.zeros((B, H, nq, 0), dtype=torch.int32, device=dev),
        )

    valid_k = bsz_h > 0  # [B, H, nk]
    sc = scores.float().masked_fill(~valid_k.unsqueeze(2), float("-inf"))
    if keep_first > 0:
        kf = min(int(keep_first), nk)
        sc = sc.clone()
        sc[..., :kf] = torch.where(valid_k[:, :, :kf].unsqueeze(2), float("inf"), float("-inf"))

    if d_val >= 1.0:
        keep_map = valid_k.unsqueeze(2).expand(B, H, nq, nk).clone()
    else:
        row_min = max(1, min(nk, int(round(min(d_head_min, d_val * 0.85) * nk))))
        row_max = max(row_min, min(nk, int(math.ceil(max(d_val, d_cap_max) * nk))))
        target_per_head = max(nq * row_min, min(nq * row_max, int(round(d_val * nq * nk))))

        if cross_head and H > 1:
            if head_log_vnorm is not None:
                vn = head_log_vnorm.to(device=dev, dtype=torch.float32)
                if vn.shape == (B, H):
                    vn_h = vn
                else:
                    gqa_vn = _gqa_ratio(H, vn.shape[1], "select_blocks_floored_kkt")
                    vn_h = vn.unsqueeze(2).expand(B, vn.shape[1], gqa_vn).reshape(B, H)
                vn_shift = vn_h - vn_h.mean(dim=-1, keepdim=True)
            else:
                vn_shift = torch.zeros((B, H), dtype=torch.float32, device=dev)
            cal_sc = sc + vn_shift.view(B, H, 1, 1)

            sorted_vals, sorted_cols = torch.sort(cal_sc, dim=-1, descending=True, stable=True)
            keep_sorted = torch.zeros((B, H, nq, nk), dtype=torch.bool, device=dev)
            keep_sorted[..., :row_min] = torch.isfinite(sorted_vals[..., :row_min])

            pool_w = row_max - row_min
            if pool_w > 0:
                head_min_k = max(nq * row_min, min(nq * row_max, int(round(min(d_head_min, d_val * 0.9) * nq * nk))))
                # Guarantee per-head floor first
                extra_floor = max(0, head_min_k - nq * row_min)
                pool_vals = sorted_vals[..., row_min:row_max]  # [B, H, nq, pool_w]
                if extra_floor > 0:
                    flat_h = pool_vals.reshape(B, H, nq * pool_w)
                    top_h = torch.topk(flat_h, min(extra_floor, nq * pool_w), dim=-1).indices
                    m_h = torch.zeros((B, H, nq * pool_w), dtype=torch.bool, device=dev)
                    m_h.scatter_(2, top_h, True)
                    keep_sorted[..., row_min:row_max] |= m_h.view(B, H, nq, pool_w) & torch.isfinite(pool_vals)

                # Allocate remaining cross-head budget globally across all H heads
                rem_Pool = torch.where(keep_sorted[..., row_min:row_max], float("-inf"), pool_vals)
                rem_flat = rem_Pool.reshape(B, H * nq * pool_w)
                cur_kept = int(keep_sorted[0].sum().item()) if B == 1 else int(keep_sorted.sum().item() // max(B, 1))
                rem_budget = max(0, min(H * nq * pool_w, H * target_per_head - cur_kept))
                if rem_budget > 0:
                    top_g = torch.topk(rem_flat, rem_budget, dim=-1).indices
                    m_g = torch.zeros((B, H * nq * pool_w), dtype=torch.bool, device=dev)
                    m_g.scatter_(1, top_g, True)
                    keep_sorted[..., row_min:row_max] |= m_g.view(B, H, nq, pool_w) & torch.isfinite(pool_vals)

            keep_map = torch.zeros((B, H, nq, nk), dtype=torch.bool, device=dev)
            keep_map.scatter_(-1, sorted_cols, keep_sorted)
        else:
            sorted_vals, sorted_cols = torch.sort(sc, dim=-1, descending=True, stable=True)
            keep_sorted = torch.zeros((B, H, nq, nk), dtype=torch.bool, device=dev)
            keep_sorted[..., :row_min] = torch.isfinite(sorted_vals[..., :row_min])
            pool_w = row_max - row_min
            extra = max(0, min(nq * pool_w, target_per_head - nq * row_min))
            if pool_w > 0 and extra > 0:
                pool_vals = sorted_vals[..., row_min:row_max].reshape(B, H, nq * pool_w)
                top_h = torch.topk(pool_vals, extra, dim=-1).indices
                m_h = torch.zeros((B, H, nq * pool_w), dtype=torch.bool, device=dev)
                m_h.scatter_(2, top_h, True)
                keep_sorted[..., row_min:row_max] = m_h.view(B, H, nq, pool_w) & torch.isfinite(
                    sorted_vals[..., row_min:row_max]
                )
            keep_map = torch.zeros((B, H, nq, nk), dtype=torch.bool, device=dev)
            keep_map.scatter_(-1, sorted_cols, keep_sorted)

    keep_map = keep_map & valid_k.unsqueeze(2)
    sel_cnt = keep_map.sum(dim=-1, dtype=torch.int32)
    max_k = max(1, int(sel_cnt.max().item()))
    # Pack ascending selected block indices padded with -1
    idx_grid = torch.where(
        keep_map,
        torch.arange(nk, device=dev, dtype=torch.int32).view(1, 1, 1, nk),
        torch.full((1, 1, 1, nk), nk + 1, dtype=torch.int32, device=dev),
    )
    sorted_idx = torch.sort(idx_grid, dim=-1).values[..., :max_k]
    sel_idx = torch.where(sorted_idx <= nk, sorted_idx, torch.full_like(sorted_idx, -1)).contiguous()
    unselected_cnt = torch.where(keep_map, torch.zeros_like(bsz_h.unsqueeze(2)), bsz_h.unsqueeze(2)).to(torch.int32)
    return sel_idx, sel_cnt.contiguous(), unselected_cnt.contiguous()


def _infer_q_blk_sz(L_qp: int, nq: int, block_k: int) -> int:
    if nq <= 0:
        return 128
    if ((L_qp + 127) // 128) == nq:
        return 128
    if block_k >= 16 and ((L_qp + block_k - 1) // block_k) == nq:
        return block_k
    if L_qp % nq == 0 and (L_qp // nq) > 0:
        return L_qp // nq
    return max(1, (L_qp + nq - 1) // nq)


def gather_kv_extra_sm120(
    qp: Tensor,
    kp: Tensor,
    vp: Tensor,
    sel_block_idx: Tensor,
    sel_block_cnt: Tensor,
    k_mean: Optional[Tensor],
    v_mean: Optional[Tensor],
    tail_log_bias: Optional[Tensor],
    scale: float,
    *,
    block_k: int = 128,
    main_precision: str = "bf16",
    head_lpt: bool = True,
    out_inv_perm: Optional[Tensor] = None,
    sinks: Optional[Tensor] = None,
    gate: Optional[Tensor] = None,
    valid_q_len: Optional[int] = None,
    valid_k_blk_sz: Optional[Tensor] = None,
    out_len: Optional[int] = None,
    kp_fp8: Optional[Tensor] = None,
    kp_fp8_scale: Optional[Tensor] = None,
    workspace: Optional[SparseWorkspacePool] = None,
) -> tuple[Tensor, Tensor]:
    """SM120 native 8:1 GQA sparse attention with fused Bivariate TN tail centroids & epilogue.

    Returns `(out [B, L, Hq, 128] bf16, base_e_lse [B, Hq, L] fp32)`, where `base_e_lse` is the exact
    pre-sink natural-log `LSE_sparse + ln(1 + tail_mass)` with zero extra HBM round-trip.
    """
    if qp.ndim != 4 or kp.ndim != 4 or vp.ndim != 4 or kp.shape != vp.shape:
        raise ValueError(
            f"gather_kv_extra_sm120: expected 4D qp [B,Lq,Hq,D] and matching kp/vp [B,Lk,Hk,D], "
            f"got qp={tuple(qp.shape)}, kp={tuple(kp.shape)}, vp={tuple(vp.shape)}"
        )
    if main_precision not in ("bf16", "fp8"):
        raise ValueError(f"gather_kv_extra_sm120: main_precision must be 'bf16' or 'fp8', got {main_precision!r}")

    B, L_qp, Hq, D = qp.shape
    Bk, Lk, Hk, Dk = kp.shape
    if Bk != B or Dk != D:
        raise ValueError("gather_kv_extra_sm120: batch or head_dim mismatch between qp and kp")
    gqa_kv = _gqa_ratio(Hq, Hk, "gather_kv_extra_sm120")

    if sel_block_idx.ndim != 4 or sel_block_cnt.ndim != 3:
        raise ValueError("gather_kv_extra_sm120: expected sel_block_idx [B,H,nq,max_k] and sel_block_cnt [B,H,nq]")
    if sel_block_idx.shape[:3] != sel_block_cnt.shape or sel_block_idx.shape[0] != B:
        raise ValueError("gather_kv_extra_sm120: sel_block_idx and sel_block_cnt shape mismatch")
    H_sel, nq, max_k = sel_block_idx.shape[1], sel_block_idx.shape[2], sel_block_idx.shape[3]
    gqa_sel = _gqa_ratio(Hq, H_sel, "gather_kv_extra_sm120(sel)")

    has_tail = (k_mean is not None) and (v_mean is not None) and (tail_log_bias is not None) and (k_mean.shape[2] > 0)
    if has_tail and k_mean is not None and v_mean is not None and tail_log_bias is not None:
        if k_mean.shape != v_mean.shape or k_mean.ndim != 4 or k_mean.shape[0] != B or k_mean.shape[3] != D:
            raise ValueError(f"gather_kv_extra_sm120: invalid k_mean/v_mean shape {tuple(k_mean.shape)}")
        if tail_log_bias.ndim != 4 or tail_log_bias.shape[0] != B or tail_log_bias.shape[2:] != (nq, k_mean.shape[2]):
            raise ValueError(f"gather_kv_extra_sm120: invalid tail_log_bias shape {tuple(tail_log_bias.shape)}")
        gqa_cm = _gqa_ratio(Hq, k_mean.shape[1], "gather_kv_extra_sm120(k_mean)")
        gqa_tb = _gqa_ratio(Hq, tail_log_bias.shape[1], "gather_kv_extra_sm120(tail_log_bias)")
        nk_extra = k_mean.shape[2]
    else:
        gqa_cm = 1
        gqa_tb = 1
        nk_extra = 0

    dev = qp.device
    gate_3d: Optional[Tensor] = None
    if gate is not None:
        if gate.ndim == 2 and B == 1 and gate.shape[1] == Hq:
            gate_3d = gate.unsqueeze(0)
        elif gate.ndim == 3 and gate.shape[0] == B and gate.shape[2] == Hq:
            gate_3d = gate
        else:
            raise ValueError(f"gather_kv_extra_sm120: expected gate [B, L, Hq] or [L, Hq], got {tuple(gate.shape)}")

    if sinks is not None and sinks.numel() != Hq:
        raise ValueError(f"gather_kv_extra_sm120: sinks numel {sinks.numel()} != Hq {Hq}")

    # Determine output sequence length `L_out`
    if out_len is not None:
        L_out = int(out_len)
    elif gate_3d is not None:
        L_out = int(gate_3d.shape[1])
    elif valid_q_len is not None and out_inv_perm is None:
        L_out = int(valid_q_len)
    else:
        L_out = L_qp

    L_valid_q = L_qp if valid_q_len is None else min(L_qp, max(0, int(valid_q_len)))

    operm_3d: Optional[Tensor] = None
    if out_inv_perm is not None:
        if out_inv_perm.ndim == 1:
            operm_3d = out_inv_perm.view(1, 1, -1).expand(B, Hq, -1)
        elif out_inv_perm.ndim == 2:
            operm_3d = out_inv_perm.unsqueeze(1).expand(B, Hq, -1)
        elif out_inv_perm.ndim == 3:
            operm_3d = out_inv_perm.expand(B, Hq, out_inv_perm.shape[2])
        else:
            raise ValueError(f"gather_kv_extra_sm120: invalid out_inv_perm shape {tuple(out_inv_perm.shape)}")
        if operm_3d.shape[-1] != L_qp:
            raise ValueError(
                f"gather_kv_extra_sm120: out_inv_perm length {operm_3d.shape[-1]} must match qp length {L_qp}"
            )

    out = torch.zeros((B, L_out, Hq, D), dtype=torch.bfloat16, device=dev)
    base_e_lse = torch.full((B, Hq, L_out), float("-inf"), dtype=torch.float32, device=dev)
    if L_qp == 0 or L_out == 0 or L_valid_q == 0 or nq == 0:
        return out, base_e_lse

    q_blk_sz = _infer_q_blk_sz(L_qp, nq, block_k)
    bm_cand = 64 if (q_blk_sz >= 64 and q_blk_sz % 64 == 0) else (32 if (q_blk_sz >= 32 and q_blk_sz % 32 == 0) else 0)
    bn_cand = 64 if (block_k == 1 or (block_k >= 64 and block_k % 64 == 0)) else (32 if block_k == 32 else 0)

    bsz_3d: Optional[Tensor] = None
    if valid_k_blk_sz is not None and block_k > 1:
        nk_tot = (Lk + block_k - 1) // block_k
        vb = valid_k_blk_sz.to(device=dev, dtype=torch.int32)
        if vb.ndim == 1 and vb.shape[0] >= nk_tot:
            bsz_3d = vb[:nk_tot].view(1, 1, nk_tot).expand(B, Hk, nk_tot)
        elif vb.ndim == 3 and vb.shape[2] >= nk_tot:
            bsz_3d = vb[:, :, :nk_tot].expand(B, Hk, nk_tot)

    can_triton = (
        triton is not None
        and qp.is_cuda
        and D == 128
        and bm_cand in (32, 64)
        and bn_cand in (32, 64)
        and qp.stride(-1) == 1
        and kp.stride(-1) == 1
        and vp.stride(-1) == 1
        and (main_precision == "bf16" or _HAS_TORCH_FP8)
    )

    if can_triton:
        BM = bm_cand
        BN = bn_cand
        n_q_tiles = triton.cdiv(L_qp, BM)
        total_ctas = B * Hq * n_q_tiles

        # Optional `head_lpt=True` descending work-count CTA schedule to eliminate SM wave-tail bubbles
        use_lpt = bool(head_lpt and total_ctas > 1)
        if use_lpt:
            tile_qblk = (torch.arange(n_q_tiles, device=dev, dtype=torch.long) * BM) // q_blk_sz
            tile_qblk = tile_qblk.clamp(0, nq - 1)
            cnt_hq = (
                sel_block_cnt
                if H_sel == Hq
                else sel_block_cnt.unsqueeze(2).expand(B, H_sel, gqa_sel, nq).reshape(B, Hq, nq)
            )
            cta_weights = cnt_hq.index_select(2, tile_qblk).reshape(-1)
            work_order = torch.argsort(cta_weights, descending=True, stable=True).to(torch.int32).contiguous()
        else:
            work_order = torch.empty((1,), dtype=torch.int32, device=dev)

        use_fp8_mma = main_precision == "fp8"
        if use_fp8_mma:
            ws = workspace
            if ws is not None:
                q_fp8 = ws.get_buffer("gkv_q_fp8", (B * L_qp * Hq, D), torch.uint8)
                q_sc = ws.get_buffer("gkv_q_sc", (B * L_qp * Hq,), torch.float32)
            else:
                q_fp8 = torch.empty((B * L_qp * Hq, D), dtype=torch.uint8, device=dev)
                q_sc = torch.empty((B * L_qp * Hq,), dtype=torch.float32, device=dev)
            _quant_4d_per_row_fp8_kernel[(B * L_qp * Hq,)](
                qp, q_fp8, q_sc, L_qp, Hq, qp.stride(0), qp.stride(1), qp.stride(2), D=D, num_warps=2
            )

            if kp_fp8 is not None and kp_fp8_scale is not None and Lk > 0:
                k_fp8 = kp_fp8.contiguous().view(torch.uint8).view(-1, D)
                k_sc = kp_fp8_scale.contiguous().view(-1)
            elif Lk > 0:
                if ws is not None:
                    k_fp8 = ws.get_buffer("gkv_k_fp8", (B * Lk * Hk, D), torch.uint8)
                    k_sc = ws.get_buffer("gkv_k_sc", (B * Lk * Hk,), torch.float32)
                else:
                    k_fp8 = torch.empty((B * Lk * Hk, D), dtype=torch.uint8, device=dev)
                    k_sc = torch.empty((B * Lk * Hk,), dtype=torch.float32, device=dev)
                _quant_4d_per_row_fp8_kernel[(B * Lk * Hk,)](
                    kp, k_fp8, k_sc, Lk, Hk, kp.stride(0), kp.stride(1), kp.stride(2), D=D, num_warps=2
                )
            else:
                k_fp8 = torch.empty((1, D), dtype=torch.uint8, device=dev)
                k_sc = torch.empty((1,), dtype=torch.float32, device=dev)
        else:
            q_fp8 = torch.empty((1,), dtype=torch.uint8, device=dev)
            q_sc = torch.empty((1,), dtype=torch.float32, device=dev)
            k_fp8 = q_fp8
            k_sc = q_sc

        d_i32 = torch.empty((1,), dtype=torch.int32, device=dev)
        d_f32 = torch.empty((1,), dtype=torch.float32, device=dev)
        bsz_arg = bsz_3d if bsz_3d is not None else d_i32
        km_arg = k_mean if (has_tail and k_mean is not None) else d_f32
        vm_arg = v_mean if (has_tail and v_mean is not None) else d_f32
        tb_arg = tail_log_bias if (has_tail and tail_log_bias is not None) else d_f32
        op_arg = operm_3d if operm_3d is not None else d_i32
        sk_arg = sinks.reshape(Hq).to(torch.float32).contiguous() if sinks is not None else d_f32
        gt_arg = gate_3d if gate_3d is not None else d_f32

        _gather_kv_extra_sm120_kernel[(total_ctas,)](
            qp,
            kp,
            vp,
            q_fp8,
            q_sc,
            k_fp8,
            k_sc,
            sel_block_idx,
            sel_block_cnt,
            bsz_arg,
            km_arg,
            vm_arg,
            tb_arg,
            work_order,
            op_arg,
            sk_arg,
            gt_arg,
            out,
            base_e_lse,
            L_qp,
            L_valid_q,
            L_out,
            Lk,
            Hq,
            nq,
            max_k,
            nk_extra,
            n_q_tiles,
            float(scale) * _LOG2E,
            qp.stride(0),
            qp.stride(1),
            qp.stride(2),
            kp.stride(0),
            kp.stride(1),
            kp.stride(2),
            vp.stride(0),
            vp.stride(1),
            vp.stride(2),
            sel_block_idx.stride(0),
            sel_block_idx.stride(1),
            sel_block_idx.stride(2),
            sel_block_idx.stride(3),
            sel_block_cnt.stride(0),
            sel_block_cnt.stride(1),
            sel_block_cnt.stride(2),
            bsz_3d.stride(0) if bsz_3d is not None else 0,
            bsz_3d.stride(1) if bsz_3d is not None else 0,
            bsz_3d.stride(2) if bsz_3d is not None else 0,
            k_mean.stride(0) if (has_tail and k_mean is not None) else 0,
            k_mean.stride(1) if (has_tail and k_mean is not None) else 0,
            k_mean.stride(2) if (has_tail and k_mean is not None) else 0,
            v_mean.stride(0) if (has_tail and v_mean is not None) else 0,
            v_mean.stride(1) if (has_tail and v_mean is not None) else 0,
            v_mean.stride(2) if (has_tail and v_mean is not None) else 0,
            tail_log_bias.stride(0) if (has_tail and tail_log_bias is not None) else 0,
            tail_log_bias.stride(1) if (has_tail and tail_log_bias is not None) else 0,
            tail_log_bias.stride(2) if (has_tail and tail_log_bias is not None) else 0,
            tail_log_bias.stride(3) if (has_tail and tail_log_bias is not None) else 0,
            operm_3d.stride(0) if operm_3d is not None else 0,
            operm_3d.stride(1) if operm_3d is not None else 0,
            operm_3d.stride(2) if operm_3d is not None else 0,
            gate_3d.stride(0) if gate_3d is not None else 0,
            gate_3d.stride(1) if gate_3d is not None else 0,
            gate_3d.stride(2) if gate_3d is not None else 0,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            base_e_lse.stride(0),
            base_e_lse.stride(1),
            base_e_lse.stride(2),
            GQA_KV=gqa_kv,
            GQA_SEL=gqa_sel,
            GQA_CM=gqa_cm,
            GQA_TB=gqa_tb,
            Q_BLK_SZ=q_blk_sz,
            BLOCK_K=block_k,
            BM=BM,
            BN=BN,
            D=D,
            MAIN_FP8=use_fp8_mma,
            USE_LPT=use_lpt,
            HAS_VALID_BLKSZ=(bsz_3d is not None),
            HAS_TAIL=has_tail,
            HAS_OUT_INV_PERM=(operm_3d is not None),
            HAS_SINKS=(sinks is not None),
            HAS_GATE=(gate_3d is not None),
            num_warps=4,
            num_stages=2,
        )
        return out, base_e_lse

    # Exact PyTorch CPU / non-Triton reference matching BF16 or FP8 Tensor Core MMA & online FP32 softmax
    if main_precision == "fp8":
        qq8, qqs = _quantize_fp8_rows_torch(qp.float(), scale_mult=1.0)
        q_mma = qq8.to(torch.float32) * qqs.unsqueeze(-1)
        if Lk > 0:
            kk8, kks = _quantize_fp8_rows_torch(kp.float(), scale_mult=1.0)
            k_mma = kk8.to(torch.float32) * kks.unsqueeze(-1)
        else:
            k_mma = kp.float()
    else:
        q_mma = qp.to(torch.bfloat16).float()
        k_mma = kp.to(torch.bfloat16).float()

    q_bf16_f = qp.to(torch.bfloat16).float()
    v_f = vp.to(torch.bfloat16).float()
    sinks_f = sinks.reshape(Hq).float().to(dev) if sinks is not None else None

    for b in range(B):
        for h in range(Hq):
            kv_h = h // gqa_kv
            sel_h = h // gqa_sel
            cm_h = h // gqa_cm
            tb_h = h // gqa_tb

            for q_blk in range(nq):
                r0 = q_blk * q_blk_sz
                r1 = min(L_valid_q, (q_blk + 1) * q_blk_sz)
                if r0 >= r1:
                    continue
                q_rows_main = q_mma[b, r0:r1, h]  # [rq, D]
                q_rows_tail = q_bf16_f[b, r0:r1, h]  # [rq, D]
                rq = r1 - r0

                n_sel = max(0, min(max_k, int(sel_block_cnt[b, sel_h, q_blk].item())))
                k_parts: list[Tensor] = []
                v_parts: list[Tensor] = []

                if n_sel > 0 and Lk > 0:
                    raw_sel = sel_block_idx[b, sel_h, q_blk, :n_sel].to(torch.long)
                    if block_k == 1:
                        valid_pos = raw_sel[(raw_sel >= 0) & (raw_sel < Lk)]
                        if valid_pos.numel() > 0:
                            k_parts.append(k_mma[b, valid_pos, kv_h])
                            v_parts.append(v_f[b, valid_pos, kv_h])
                    else:
                        nk_max = (Lk + block_k - 1) // block_k
                        for kb in raw_sel.tolist():
                            if 0 <= kb < nk_max:
                                ks0 = kb * block_k
                                bsz_lim = int(bsz_3d[b, kv_h, kb].item()) if bsz_3d is not None else block_k
                                ks1 = min(Lk, ks0 + max(0, bsz_lim))
                                if ks1 > ks0:
                                    k_parts.append(k_mma[b, ks0:ks1, kv_h])
                                    v_parts.append(v_f[b, ks0:ks1, kv_h])

                logits_list: list[Tensor] = []
                vals_list: list[Tensor] = []
                if k_parts:
                    k_cat = torch.cat(k_parts, dim=0)  # [M_sel, D]
                    v_cat = torch.cat(v_parts, dim=0)
                    logits_list.append(torch.matmul(q_rows_main, k_cat.t()) * float(scale))
                    vals_list.append(v_cat)

                if has_tail and k_mean is not None and v_mean is not None and tail_log_bias is not None:
                    tb_row = tail_log_bias[b, tb_h, q_blk].float()  # [nk_extra]
                    fin_mask = tb_row > -1e29
                    if bool(fin_mask.any().item()):
                        kc_sel = k_mean[b, cm_h, fin_mask].to(torch.bfloat16).float()
                        vc_sel = v_mean[b, cm_h, fin_mask].to(torch.bfloat16).float()
                        tb_sel = tb_row[fin_mask]
                        logits_tail = torch.matmul(q_rows_tail, kc_sel.t()) * float(scale) + tb_sel.unsqueeze(0)
                        logits_list.append(logits_tail)
                        vals_list.append(vc_sel)

                if logits_list:
                    all_logits = torch.cat(logits_list, dim=-1)  # [rq, M_tot]
                    all_vals = torch.cat(vals_list, dim=0)  # [M_tot, D]
                    lse_r = torch.logsumexp(all_logits, dim=-1)  # [rq]
                    fin_lse = torch.isfinite(lse_r)
                    safe_lse = torch.where(fin_lse, lse_r, torch.zeros_like(lse_r))
                    probs = torch.where(
                        fin_lse.unsqueeze(-1),
                        torch.exp(all_logits - safe_lse.unsqueeze(-1)),
                        torch.zeros_like(all_logits),
                    )
                    o_r = torch.matmul(probs, all_vals)
                else:
                    lse_r = torch.full((rq,), float("-inf"), dtype=torch.float32, device=dev)
                    o_r = torch.zeros((rq, D), dtype=torch.float32, device=dev)

                if sinks_f is not None:
                    fin_lse = torch.isfinite(lse_r)
                    w_s = torch.where(fin_lse, torch.sigmoid(lse_r - sinks_f[h]), torch.zeros_like(lse_r))
                    o_r = o_r * w_s.unsqueeze(-1)

                if operm_3d is not None:
                    dst_idx = operm_3d[b, h, r0:r1].to(torch.long)
                    valid_dst = (dst_idx >= 0) & (dst_idx < L_out)
                    if bool(valid_dst.any().item()):
                        d_keep = dst_idx[valid_dst]
                        o_keep = o_r[valid_dst]
                        l_keep = lse_r[valid_dst]
                        if gate_3d is not None:
                            g_keep = torch.sigmoid(gate_3d[b, d_keep, h].float()).unsqueeze(-1)
                            o_keep = o_keep * g_keep
                        out[b, d_keep, h] = o_keep.to(torch.bfloat16)
                        base_e_lse[b, h, d_keep] = l_keep
                else:
                    r_lim = min(r1, L_out)
                    if r_lim > r0:
                        cnt_r = r_lim - r0
                        o_keep = o_r[:cnt_r]
                        if gate_3d is not None:
                            g_keep = torch.sigmoid(gate_3d[b, r0:r_lim, h].float()).unsqueeze(-1)
                            o_keep = o_keep * g_keep
                        out[b, r0:r_lim, h] = o_keep.to(torch.bfloat16)
                        base_e_lse[b, h, r0:r_lim] = lse_r[:cnt_r]

    return out, base_e_lse


@torch.no_grad()
def run_self_test(device: str | torch.device = "cpu") -> dict[str, float]:
    """Run numerical parity & Bivariate TN probability-mass conservation self-tests on `device`."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(42)
    B, L, Hq, Hk, D = 1, 512, 16, 2, 128
    block_k = 128
    nq = L // 128
    nk = L // block_k
    scale = D**-0.5

    q = (torch.randn((B, L, Hq, D), generator=g, dtype=torch.float32) * 0.7).to(device=dev, dtype=torch.bfloat16)
    k = (torch.randn((B, L, Hk, D), generator=g, dtype=torch.float32) * 0.7).to(device=dev, dtype=torch.bfloat16)
    v = (torch.randn((B, L, Hk, D), generator=g, dtype=torch.float32) * 0.7).to(device=dev, dtype=torch.bfloat16)

    # Exact FP32 GQA reference
    rep = Hq // Hk
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(rep, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(rep, dim=1)
    s_ref = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    lse_ref = torch.logsumexp(s_ref, dim=-1)  # [B, Hq, L]
    o_ref = torch.matmul(torch.softmax(s_ref, dim=-1), vf).transpose(1, 2)  # [B, L, Hq, D]

    ws = SparseWorkspacePool(dev)
    perm_pad = torch.arange(L, device=dev, dtype=torch.int32).view(1, 1, L).expand(B, Hq, L).contiguous()
    valid_q = torch.ones((L,), device=dev, dtype=torch.bool)
    valid_blk_sz = torch.full((nk,), block_k, device=dev, dtype=torch.int32)

    qp, qm, qex2, q_pair_fp8, q_pair_scale, q_proto_ex2 = fused_q_prototypes_fp8(
        q, perm_pad, valid_q, scale, subq_mode="pc", pc_iters=1, workspace=ws
    )
    k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_lognorm, head_log_vnorm = fused_k_block_stats_fp8(
        k, v, valid_blk_sz, block_k=block_k, workspace=ws
    )

    # Test 1: 100% density (`all blocks selected, tail = -inf`)
    all_idx = torch.arange(nk, device=dev, dtype=torch.int32).view(1, 1, 1, nk).expand(B, Hq, nq, nk).contiguous()
    all_cnt = torch.full((B, Hq, nq), nk, device=dev, dtype=torch.int32)
    neg_inf_tail = torch.full((B, Hq, nq, nk), float("-inf"), device=dev, dtype=torch.float32)

    out_100, lse_100 = gather_kv_extra_sm120(
        qp, k, v, all_idx, all_cnt, k_mean, v_mean, neg_inf_tail, scale,
        block_k=block_k, main_precision="bf16", head_lpt=True, out_inv_perm=perm_pad, workspace=ws,
    )
    cos_100 = float(F.cosine_similarity(out_100.float().flatten(), o_ref.flatten(), dim=0).item())
    rel_l2_100 = float(((out_100.float() - o_ref).norm() / o_ref.norm().clamp(min=1e-12)).item())
    lse_mae_100 = float((lse_100 - lse_ref).abs().mean().item())
    assert cos_100 >= 0.9999 and rel_l2_100 < 3e-3, f"100% density parity failed: cos={cos_100}, rel_l2={rel_l2_100}"

    # Test 2: 25% density with vs without Bivariate TN `tail_log_bias` (using L=2048 -> nk=16 blocks)
    L2 = 2048
    nq2 = L2 // 128
    nk2 = L2 // block_k
    q2 = (torch.randn((B, L2, Hq, D), generator=g, dtype=torch.float32) * 0.65).to(device=dev, dtype=torch.bfloat16)
    k2 = (torch.randn((B, L2, Hk, D), generator=g, dtype=torch.float32) * 0.65).to(device=dev, dtype=torch.bfloat16)
    v2 = (torch.randn((B, L2, Hk, D), generator=g, dtype=torch.float32) * 0.65).to(device=dev, dtype=torch.bfloat16)

    s_ref2 = torch.matmul(
        q2.float().transpose(1, 2),
        k2.float().transpose(1, 2).repeat_interleave(rep, dim=1).transpose(-1, -2),
    ) * scale
    lse_ref2 = torch.logsumexp(s_ref2, dim=-1)

    perm2 = torch.arange(L2, device=dev, dtype=torch.int32).view(1, 1, L2).expand(B, Hq, L2).contiguous()
    vq2 = torch.ones((L2,), device=dev, dtype=torch.bool)
    vbsz2 = torch.full((nk2,), block_k, device=dev, dtype=torch.int32)
    qp2, _qm2, qex2_2, qfp8_2, qsc_2, qpex2_2 = fused_q_prototypes_fp8(q2, perm2, vq2, scale, workspace=ws)
    km2, vm2, kv2, kfp8_2, ksc_2, vres2, hvn2 = fused_k_block_stats_fp8(k2, v2, vbsz2, block_k=block_k, workspace=ws)
    sc2 = score_subq_2proto_fp8(qfp8_2, qsc_2, kfp8_2, ksc_2, vbsz2, v_res_bias=vres2, beta_kbias=0.25, workspace=ws)
    sel_idx2, sel_cnt2, unsel_cnt2 = select_blocks_floored_kkt(sc2, vbsz2, 0.25, head_log_vnorm=hvn2)

    _, lse_25_nocomp = gather_kv_extra_sm120(
        qp2, k2, v2, sel_idx2, sel_cnt2, None, None, None, scale, block_k=block_k, workspace=ws
    )
    tail_bias2 = compute_bivar_tn_tail_log_bias(
        unsel_cnt2, vbsz2, qex2_2, kv2, scale, q_proto_ex2=qpex2_2, tn_c_sig=1.0, tn_rho=1.0, workspace=ws
    )
    _, lse_25_tn = gather_kv_extra_sm120(
        qp2, k2, v2, sel_idx2, sel_cnt2, km2, vm2, tail_bias2, scale, block_k=block_k, workspace=ws
    )

    drop_nocomp = float((lse_25_nocomp - lse_ref2).mean().item())
    err_tn = float((lse_25_tn - lse_ref2).mean().abs().item())
    assert err_tn < 0.05 and drop_nocomp < -0.5, f"25% TN LSE check failed: err_tn={err_tn}, drop_nocomp={drop_nocomp}"

    return {
        "cos_100": cos_100,
        "rel_l2_100": rel_l2_100,
        "lse_mae_100": lse_mae_100,
        "lse_drop_25_uncomp": drop_nocomp,
        "lse_mean_err_25_bivar_tn": err_tn,
    }


__all__ = [
    "DEFAULT_MAX_SCORE_SLAB_BYTES",
    "DEFAULT_MAX_WORKSPACE_BYTES",
    "FP8_DTYPE",
    "SM120_MAX_SMEM_BYTES",
    "SparseWorkspacePool",
    "clear_sparse_workspace_pools",
    "compute_bivar_tn_tail_log_bias",
    "fused_k_block_stats_fp8",
    "fused_q_prototypes_fp8",
    "gather_kv_extra_sm120",
    "get_sparse_workspace_pool",
    "run_self_test",
    "score_subq_2proto_fp8",
    "select_blocks_floored_kkt",
]
