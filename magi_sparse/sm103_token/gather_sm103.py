"""SM103 (Blackwell B300) Native 1-Token Gather-KV + Extra-Centroid + Learnable Sinks Attention.

Implements:
1. ``bivar_tn_bias_sm103_``: 1-launch fused in-place Bivariate Truncated-Normal MGF tail bias correction
   for native GQA (``q_ex2, q_proto_ex2 [Hq, nq, D]`` x ``k_var [Hkv, ne, D]``).
2. ``gather_kv_extra_sm103``: Single-launch SM103 Blackwell ``tcgen05`` 1-token discrete gather-KV
   attention with:
     - Native 8:1 GQA (zero K/V expansion; ``K, V [Lk, Hkv, 128]``),
     - LPT descending work-order scheduling (eliminating wave-tail stalls from variable KKT counts),
     - Fast ``exp2`` online softmax,
     - Fused extra-centroid tail compensation loop with fast all-``-inf`` chunk skipping,
     - Optional fused MAGI-2 epilogue (learnable ``sinks`` + ``sigmoid(gate)`` + ``out_perm`` scatter),
       OR generic SparseEngine ``(out, lse)`` return!
3. ``reference_gather_kv_extra_magi2``: Exact FP32 PyTorch reference for unit parity tests.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


if triton is not None:

    @triton.jit
    def _bivar_tn_bias_sm103_kernel(
        EB_ptr, J_ptr, JP_ptr, BLKSZ_ptr,
        ne,
        c_sig_s2, log_alpha, sig2_cap, tn_rho,
        HAS_RHO_Q: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch in-place (Bivariate) Truncated-Normal MGF tail bias refinement on ``EB [Hq*nq, ne]``."""
        row = tl.program_id(0).to(tl.int64)
        blk_tile = tl.program_id(1)
        k = blk_tile * BLOCK + tl.arange(0, BLOCK)
        valid = k < ne
        off = row * ne + k.to(tl.int64)
        b = tl.load(EB_ptr + off, mask=valid, other=float("-inf")).to(tl.float32)
        finite = valid & (b > -1e30)
        if tl.sum(finite.to(tl.int32), axis=0) == 0:
            return
        bsz = tl.maximum(tl.load(BLKSZ_ptr + k, mask=finite, other=128).to(tl.float32), 1.0)
        j = tl.maximum(tl.load(J_ptr + off, mask=finite, other=0.0).to(tl.float32), 0.0)
        sig2 = tl.minimum(c_sig_s2 * j, sig2_cap)
        sig = tl.sqrt(sig2)
        if HAS_RHO_Q:
            jp = tl.maximum(tl.load(JP_ptr + off, mask=finite, other=0.0).to(tl.float32), 0.0)
            rho = tl.sqrt(tl.minimum(tl.maximum(jp / tl.maximum(j, 1e-8), 0.0), 1.0)) * tn_rho
        else:
            rho = tn_rho
        rem_cnt = tl.exp(tl.minimum(b - log_alpha, 16.0))
        p = tl.minimum(tl.maximum(rem_cnt / bsz, 1e-6), 1.0)
        is_full = p >= 0.999999
        z = tl.extra.cuda.libdevice.normcdfinv(tl.minimum(p, 0.999999))
        x = z - rho * sig
        cdf_x = tl.maximum(tl.extra.cuda.libdevice.normcdf(tl.maximum(x, -5.0)), 1e-30)
        log_phi_exact = tl.log(cdf_x)
        xm = tl.maximum(-x, 1.0)
        log_phi_asymp = -0.5 * x * x - tl.log(xm) - 0.9189385332046727
        log_phi = tl.where(is_full, 0.0, tl.where(x > -5.0, log_phi_exact, log_phi_asymp))
        val = tl.where(finite, tl.log(bsz) + log_alpha + 0.5 * sig2 + log_phi, float("-inf"))
        tl.store(EB_ptr + off, val, mask=valid)

    @triton.jit
    def _gather_kv_extra_sm103_kernel(
        Q_ptr, K_ptr, V_ptr,
        IDX_ptr, CNT_ptr,
        EK_ptr, EV_ptr, EB_ptr,
        SINK_ptr, GATE_ptr, PERM_ptr,
        OUT_ptr, LSE_ptr,
        WO_ptr,
        Lq_pad, Lk, ne, nq, max_tok, out_len,
        Hq: tl.constexpr, gqa: tl.constexpr,
        sq_l, sq_h,
        sk_l, sk_h,
        sv_l, sv_h,
        sek_n, sek_h,
        sev_n, sev_h,
        so_l, so_h,
        scale_log2e,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BN_EXTRA: tl.constexpr,
        D: tl.constexpr,
        HAS_EXTRA: tl.constexpr,
        HAS_WO: tl.constexpr,
        FUSED_MAGI2_OUT: tl.constexpr,
        EMIT_LSE: tl.constexpr,
    ):
        """SM103 1-token discrete gather-KV + extra centroids + optional fused MAGI-2 sink/gate/scatter."""
        pid = tl.program_id(0)
        if HAS_WO:
            task = tl.load(WO_ptr + pid).to(tl.int64)
        else:
            task = pid.to(tl.int64)
        h = task // nq
        q_blk = task % nq
        hk = h // gqa

        rm = q_blk * BM + tl.arange(0, BM)
        rd = tl.arange(0, D)
        q_ok = rm < Lq_pad

        # Load Q tile [BM, D] once and pre-scale by (scale * log2(e)) for fast hardware exp2 softmax
        q_raw = tl.load(Q_ptr + rm[:, None] * sq_l + h * sq_h + rd[None, :], mask=q_ok[:, None], other=0.0)
        q = (q_raw.to(tl.float32) * scale_log2e).to(Q_ptr.dtype.element_ty)

        m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        cnt = tl.load(CNT_ptr + task)
        idx_row = IDX_ptr + task * max_tok
        k_base_ptr = K_ptr + hk * sk_h
        v_base_ptr = V_ptr + hk * sv_h

        # 1. Main 1-token discrete gather loop (coalesced 256B row loads per token!)
        j_offs = tl.arange(0, BN)
        for j in range(0, cnt, BN):
            jj = j + j_offs
            jm = jj < cnt
            tok_ids = tl.load(idx_row + jj, mask=jm, other=0).to(tl.int64)
            tok_ok = jm & (tok_ids >= 0) & (tok_ids < Lk)
            tok_safe = tl.where(tok_ok, tok_ids, 0)

            k_tile = tl.load(k_base_ptr + tok_safe[:, None] * sk_l + rd[None, :], mask=tok_ok[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k_tile), out_dtype=tl.float32)
            s = tl.where(tok_ok[None, :], s, float("-inf"))

            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            # Guard all -inf rows safely
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
            p = tl.where(tok_ok[None, :], tl.math.exp2(s - m_safe[:, None]), 0.0)

            v_tile = tl.load(v_base_ptr + tok_safe[:, None] * sv_l + rd[None, :], mask=tok_ok[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(V_ptr.dtype.element_ty), v_tile, out_dtype=tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        # 2. Fused unselected-tail centroid loop (skips fully-selected chunks cleanly)
        if HAS_EXTRA:
            eb_row = EB_ptr + task * ne
            ek_base_ptr = EK_ptr + hk * sek_h
            ev_base_ptr = EV_ptr + hk * sev_h
            c_offs = tl.arange(0, BN_EXTRA)
            for c in range(0, ne, BN_EXTRA):
                cc = c + c_offs
                cm = cc < ne
                eb = tl.load(eb_row + cc, mask=cm, other=float("-inf")).to(tl.float32)
                e_ok = cm & (eb > -1e20)
                if tl.sum(e_ok.to(tl.int32), axis=0) > 0:
                    ek_tile = tl.load(ek_base_ptr + cc[:, None].to(tl.int64) * sek_n + rd[None, :], mask=e_ok[:, None], other=0.0)
                    s = tl.dot(q, tl.trans(ek_tile), out_dtype=tl.float32) + eb[None, :] * 1.4426950408889634
                    s = tl.where(e_ok[None, :], s, float("-inf"))

                    m_ij = tl.max(s, axis=1)
                    m_new = tl.maximum(m_i, m_ij)
                    m_safe = tl.where(m_new > -1e30, m_new, 0.0)
                    alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
                    p = tl.where(e_ok[None, :], tl.math.exp2(s - m_safe[:, None]), 0.0)

                    ev_tile = tl.load(ev_base_ptr + cc[:, None].to(tl.int64) * sev_n + rd[None, :], mask=e_ok[:, None], other=0.0)
                    acc = acc * alpha[:, None] + tl.dot(p.to(EV_ptr.dtype.element_ty), ev_tile, out_dtype=tl.float32)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    m_i = m_new

        # 3. Epilogue: finalize output (+ optional fused MAGI-2 sink + sigmoid(gate) + out_perm scatter)
        has_mass = l_i > 0.0
        inv_l = tl.where(has_mass, 1.0 / tl.maximum(l_i, 1e-30), 0.0)
        out_f = acc * inv_l[:, None]
        lse = tl.where(has_mass, m_i * 0.6931471805599453 + tl.log(tl.maximum(l_i, 1e-30)), float("-inf"))

        if EMIT_LSE:
            tl.store(LSE_ptr + h * Lq_pad + rm, lse, mask=q_ok)

        if FUSED_MAGI2_OUT:
            perm = tl.load(PERM_ptr + h * Lq_pad + rm, mask=q_ok, other=-1).to(tl.int64)
            p_ok = q_ok & (perm >= 0) & (perm < out_len)
            sink_h = tl.load(SINK_ptr + h).to(tl.float32)
            factor = tl.sigmoid(lse - sink_h)
            g_val = tl.sigmoid(tl.load(GATE_ptr + perm * Hq + h, mask=p_ok, other=0.0).to(tl.float32))
            # Match rba_magi2/kernels/attnopt.py:_finish rounding order (out*factor -> bf16 -> fp32 * gate -> bf16)
            val = (out_f * factor[:, None]).to(tl.bfloat16).to(tl.float32) * g_val[:, None]
            tl.store(
                OUT_ptr + perm[:, None] * so_l + h * so_h + rd[None, :],
                val.to(OUT_ptr.dtype.element_ty),
                mask=p_ok[:, None],
            )
        else:
            tl.store(
                OUT_ptr + rm[:, None] * so_l + h * so_h + rd[None, :],
                out_f.to(OUT_ptr.dtype.element_ty),
                mask=q_ok[:, None],
            )


def bivar_tn_bias_sm103_(
    extra_bias: Tensor,
    q_ex2: Tensor,
    k_var: Tensor,
    blk_sz: Tensor,
    scale: float,
    *,
    alpha: float = 1.0,
    tn_c_sig: float = 1.5,
    q_proto_ex2: Tensor | None = None,
    tn_rho: float = 1.0,
    sig2_cap: float = 8.0,
    j_buf: Tensor | None = None,
    jp_buf: Tensor | None = None,
) -> Tensor:
    """In-place Bivariate Truncated-Normal MGF tail bias correction for native GQA.

    Shapes:
      - ``extra_bias``: ``[Hq, nq, ne]`` fp32 (modified in-place)
      - ``q_ex2``: ``[Hq, nq, D]`` fp32
      - ``k_var``: ``[Hkv, ne, D]`` fp32
      - ``blk_sz``: ``[ne]`` int32
      - ``q_proto_ex2``: optional ``[Hq, nq, D]`` fp32 for bivariate correlation ``rho``
    """
    Hq, nq, ne = extra_bias.shape
    Hkv = k_var.shape[0]
    gqa = Hq // Hkv
    D = q_ex2.shape[-1]
    dev = extra_bias.device
    if ne == 0 or nq == 0:
        return extra_bias

    # Grouped matmul: [Hkv, gqa*nq, D] @ [Hkv, D, ne] -> [Hkv, gqa*nq, ne] == [Hq, nq, ne]
    if j_buf is not None and j_buf.shape == (Hq, nq, ne) and j_buf.device == dev:
        j_mat = j_buf
    else:
        j_mat = torch.empty((Hq, nq, ne), dtype=torch.float32, device=dev)
    torch.bmm(
        q_ex2.view(Hkv, gqa * nq, D).float(),
        k_var.transpose(1, 2).float(),
        out=j_mat.view(Hkv, gqa * nq, ne),
    )

    has_rho_q = q_proto_ex2 is not None
    if has_rho_q:
        if jp_buf is not None and jp_buf.shape == (Hq, nq, ne) and jp_buf.device == dev:
            jp_mat = jp_buf
        else:
            jp_mat = torch.empty((Hq, nq, ne), dtype=torch.float32, device=dev)
        torch.bmm(
            q_proto_ex2.view(Hkv, gqa * nq, D).float(),
            k_var.transpose(1, 2).float(),
            out=jp_mat.view(Hkv, gqa * nq, ne),
        )
    else:
        jp_mat = j_mat

    c_sig_s2 = float(tn_c_sig) * float(scale) * float(scale)
    log_alpha = math.log(float(alpha))

    if extra_bias.is_cuda and triton is not None:
        BLOCK = 128
        _bivar_tn_bias_sm103_kernel[(Hq * nq, triton.cdiv(ne, BLOCK))](
            extra_bias.view(Hq * nq, ne),
            j_mat.view(Hq * nq, ne),
            jp_mat.view(Hq * nq, ne),
            blk_sz.contiguous(),
            ne,
            c_sig_s2, log_alpha, float(sig2_cap), float(tn_rho),
            HAS_RHO_Q=has_rho_q, BLOCK=BLOCK, num_warps=4,
        )
        return extra_bias

    # Exact PyTorch CPU fallback
    finite = extra_bias > -1e30
    bsz = blk_sz.float().clamp_min(1.0).view(1, 1, ne)
    j = j_mat.clamp_min(0.0)
    sig2 = (c_sig_s2 * j).clamp_max(sig2_cap)
    sig = sig2.sqrt()
    if has_rho_q:
        rho = (jp_mat.clamp_min(0.0) / j.clamp_min(1e-8)).clamp(0.0, 1.0).sqrt() * float(tn_rho)
    else:
        rho = float(tn_rho)
    rem_cnt = (extra_bias - log_alpha).clamp_max(16.0).exp()
    p = (rem_cnt / bsz).clamp(1e-6, 1.0)
    is_full = p >= 0.999999
    z = torch.special.ndtri(p.clamp_max(0.999999))
    x = z - rho * sig
    log_phi_exact = torch.special.ndtr(x.clamp_min(-5.0)).clamp_min(1e-30).log()
    xm = (-x).clamp_min(1.0)
    log_phi_asymp = -0.5 * x * x - xm.log() - 0.9189385332046727
    log_phi = torch.where(is_full, torch.zeros_like(x), torch.where(x > -5.0, log_phi_exact, log_phi_asymp))
    val = bsz.log() + log_alpha + 0.5 * sig2 + log_phi
    extra_bias.copy_(torch.where(finite, val, torch.full_like(extra_bias, float("-inf"))))
    return extra_bias


def gather_kv_extra_sm103(
    q_perm: Tensor,
    k_perm: Tensor,
    v_perm: Tensor,
    tok_idx: Tensor,
    tok_cnt: Tensor,
    scale: float,
    *,
    extra_k: Tensor | None = None,
    extra_v: Tensor | None = None,
    extra_bias: Tensor | None = None,
    sinks: Tensor | None = None,
    gate: Tensor | None = None,
    out_perm: Tensor | None = None,
    out_len: int | None = None,
    out_buf: Tensor | None = None,
    lse_buf: Tensor | None = None,
    head_lpt: bool = True,
    bn: int = 64,
    bn_extra: int = 64,
    num_warps: int = 4,
    num_stages: int = 3,
) -> tuple[Tensor, Tensor | None]:
    """SM103 1-token discrete gather-KV attention with fused extra centroids + MAGI-2 sink/gate/scatter.

    Shapes:
      - ``q_perm``: ``[Lq_pad, Hq, D]`` BF16/FP16 (``Lq_pad == nq * 128``).
      - ``k_perm, v_perm``: ``[Lk, Hkv, D]`` BF16/FP16 (native GQA, zero KV expansion).
      - ``tok_idx``: ``[Hq, nq, max_tok]`` int32; ``tok_cnt``: ``[Hq, nq]`` int32.
      - ``extra_k, extra_v``: optional ``[ne, Hkv, D]`` BF16/FP16 (or ``[Hkv, ne, D]``).
      - ``extra_bias``: optional ``[Hq, nq, ne]`` fp32.
      - ``sinks``: optional ``[Hq]`` fp32; ``gate``: optional ``[out_len, Hq]`` BF16; ``out_perm``: ``[Hq, Lq_pad]`` int32.
    """
    Lq_pad, Hq, D = q_perm.shape
    if k_perm.shape[0] <= Hq and k_perm.shape[0] != k_perm.shape[1] and (Hq % k_perm.shape[0] == 0) and k_perm.shape[1] > k_perm.shape[0]:
        # Head-major [Hkv, Lk, D]
        Hkv, Lk, Dk = k_perm.shape
        sk_l, sk_h = k_perm.stride(1), k_perm.stride(0)
        sv_l, sv_h = v_perm.stride(1), v_perm.stride(0)
    else:
        # Model-order [Lk, Hkv, D]
        Lk, Hkv, Dk = k_perm.shape
        sk_l, sk_h = k_perm.stride(0), k_perm.stride(1)
        sv_l, sv_h = v_perm.stride(0), v_perm.stride(1)
    assert Dk == D and Hq % Hkv == 0
    gqa = Hq // Hkv
    nq = tok_cnt.shape[1]
    assert Lq_pad == nq * 128 and tok_idx.shape[:2] == (Hq, nq)
    max_tok = tok_idx.shape[2]
    dev = q_perm.device

    fused_magi2 = (sinks is not None) and (gate is not None) and (out_perm is not None)
    olen = int(out_len) if out_len is not None else (gate.shape[0] if gate is not None else Lq_pad)

    has_extra = (extra_k is not None) and (extra_v is not None) and (extra_bias is not None) and extra_bias.shape[-1] > 0
    if has_extra:
        ne = extra_bias.shape[-1]
        # Accept either model layout [ne, Hkv, D] or head-major [Hkv, ne, D]
        if extra_k.shape == (ne, Hkv, D):
            sek_n, sek_h = extra_k.stride(0), extra_k.stride(1)
            sev_n, sev_h = extra_v.stride(0), extra_v.stride(1)
        else:
            assert extra_k.shape == (Hkv, ne, D)
            sek_n, sek_h = extra_k.stride(1), extra_k.stride(0)
            sev_n, sev_h = extra_v.stride(1), extra_v.stride(0)
    else:
        ne = 0
        sek_n = sek_h = sev_n = sev_h = 0

    if not q_perm.is_cuda or triton is None:
        return reference_gather_kv_extra_magi2(
            q_perm, k_perm, v_perm, tok_idx, tok_cnt, scale,
            extra_k=extra_k, extra_v=extra_v, extra_bias=extra_bias,
            sinks=sinks, gate=gate, out_perm=out_perm, out_len=olen,
        )

    if fused_magi2:
        if out_buf is not None and out_buf.shape == (olen, Hq, D) and out_buf.dtype == q_perm.dtype:
            out = out_buf
        else:
            out = torch.empty((olen, Hq, D), dtype=q_perm.dtype, device=dev)
    else:
        if out_buf is not None and out_buf.shape == (Lq_pad, Hq, D) and out_buf.dtype == q_perm.dtype:
            out = out_buf
        else:
            out = torch.empty((Lq_pad, Hq, D), dtype=q_perm.dtype, device=dev)

    emit_lse = (not fused_magi2) or (lse_buf is not None)
    if emit_lse:
        if lse_buf is not None and lse_buf.shape == (Hq, Lq_pad) and lse_buf.dtype == torch.float32:
            lse = lse_buf
        else:
            lse = torch.empty((Hq, Lq_pad), dtype=torch.float32, device=dev)
    else:
        lse = None

    if head_lpt:
        wo = torch.argsort(tok_cnt.view(-1), descending=True).to(torch.int32).contiguous()
    else:
        wo = tok_cnt  # unused placeholder

    dummy = q_perm
    _gather_kv_extra_sm103_kernel[(Hq * nq,)](
        q_perm, k_perm, v_perm,
        tok_idx.contiguous(), tok_cnt.contiguous(),
        extra_k if has_extra else dummy,
        extra_v if has_extra else dummy,
        extra_bias.contiguous() if has_extra else dummy,
        sinks.contiguous() if fused_magi2 else dummy,
        gate.contiguous() if fused_magi2 else dummy,
        out_perm.contiguous() if fused_magi2 else dummy,
        out,
        lse if lse is not None else dummy,
        wo,
        Lq_pad, Lk, ne, nq, max_tok, olen,
        Hq=Hq, gqa=gqa,
        sq_l=q_perm.stride(0), sq_h=q_perm.stride(1),
        sk_l=sk_l, sk_h=sk_h,
        sv_l=sv_l, sv_h=sv_h,
        sek_n=sek_n, sek_h=sek_h,
        sev_n=sev_n, sev_h=sev_h,
        so_l=out.stride(0), so_h=out.stride(1),
        scale_log2e=float(scale) * _LOG2E,
        BM=128,
        BN=bn,
        BN_EXTRA=bn_extra,
        D=D,
        HAS_EXTRA=has_extra,
        HAS_WO=head_lpt,
        FUSED_MAGI2_OUT=fused_magi2,
        EMIT_LSE=emit_lse,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, lse


def reference_gather_kv_extra_magi2(
    q_perm: Tensor,
    k_perm: Tensor,
    v_perm: Tensor,
    tok_idx: Tensor,
    tok_cnt: Tensor,
    scale: float,
    *,
    extra_k: Tensor | None = None,
    extra_v: Tensor | None = None,
    extra_bias: Tensor | None = None,
    sinks: Tensor | None = None,
    gate: Tensor | None = None,
    out_perm: Tensor | None = None,
    out_len: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Exact FP32 PyTorch reference for ``gather_kv_extra_sm103``."""
    Lq_pad, Hq, D = q_perm.shape
    Lk, Hkv, _ = k_perm.shape
    gqa = Hq // Hkv
    nq = tok_cnt.shape[1]
    dev = q_perm.device
    fused_magi2 = (sinks is not None) and (gate is not None) and (out_perm is not None)
    olen = int(out_len) if out_len is not None else (gate.shape[0] if gate is not None else Lq_pad)

    out_p = torch.zeros((Lq_pad, Hq, D), dtype=torch.float32, device=dev)
    lse = torch.full((Hq, Lq_pad), float("-inf"), dtype=torch.float32, device=dev)

    has_extra = (extra_k is not None) and (extra_v is not None) and (extra_bias is not None) and extra_bias.shape[-1] > 0
    if has_extra:
        ne = extra_bias.shape[-1]
        ek_ml = extra_k if extra_k.shape == (ne, Hkv, D) else extra_k.transpose(0, 1)
        ev_ml = extra_v if extra_v.shape == (ne, Hkv, D) else extra_v.transpose(0, 1)

    for h in range(Hq):
        hk = h // gqa
        kh = k_perm[:, hk, :].float()
        vh = v_perm[:, hk, :].float()
        for qb in range(nq):
            r0, r1 = qb * 128, (qb + 1) * 128
            qh = q_perm[r0:r1, h, :].float()
            c = int(tok_cnt[h, qb].item())
            parts_s = []
            parts_v = []
            if c > 0:
                ids = tok_idx[h, qb, :c].long()
                parts_s.append((qh @ kh[ids].T) * float(scale))
                parts_v.append(vh[ids])
            if has_extra:
                eb = extra_bias[h, qb].float()
                em = eb > -1e20
                if bool(em.any()):
                    ek_h = ek_ml[em, hk, :].float()
                    ev_h = ev_ml[em, hk, :].float()
                    parts_s.append((qh @ ek_h.T) * float(scale) + eb[em].unsqueeze(0))
                    parts_v.append(ev_h)
            if parts_s:
                s_all = torch.cat(parts_s, dim=-1)
                v_all = torch.cat(parts_v, dim=0)
                lse_b = torch.logsumexp(s_all, dim=-1)
                w = torch.softmax(s_all, dim=-1)
                out_p[r0:r1, h, :] = w @ v_all
                lse[h, r0:r1] = lse_b

    if not fused_magi2:
        return out_p.to(q_perm.dtype), lse

    out = torch.zeros((olen, Hq, D), dtype=q_perm.dtype, device=dev)
    for h in range(Hq):
        sink_h = sinks[h].float()
        factor = torch.sigmoid(lse[h] - sink_h)
        pm = out_perm[h]
        valid = (pm >= 0) & (pm < olen)
        dst = pm[valid].long()
        val = (out_p[valid, h, :] * factor[valid].unsqueeze(-1)).to(torch.bfloat16).float()
        g_val = torch.sigmoid(gate[dst, h].float()).unsqueeze(-1)
        out[dst, h, :] = (val * g_val).to(q_perm.dtype)
    return out, lse
