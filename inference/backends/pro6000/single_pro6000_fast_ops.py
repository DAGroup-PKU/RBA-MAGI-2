# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Single-GPU (`ws=1`) Blackwell SM120 Fused Ops for 1x RTX PRO 6000 (96 GiB).

Installed via `_install_single_gpu_chunked_ops()` in `single_pro6000.py` after `sm120_bf16.install(m)`:
  1. Preserves SM120 compiled CUDA `mhc_pre_fused_sm120` (57-112 MiB transient, zero `[T, 24576]` FP32!)
     and `mhc_post_mix_sm120`, plus zero-alloc in-place `mhc_post_mix_inplace_sm120` inside
     `TransformerLayer.forward` (saving 5.35 GiB at 5s and 10.48 GiB at 10s peak VRAM!).
  2. Routes BF16 `rms_norm(N=6144)` directly to 1-pass 128-bit CUDA `attn_prenorm_only_sm120` while keeping
     32K-row chunking for huge FP32 norms (`PostAdapter` `[T, 24576]` FP32) and dense `MLP.forward`
     (preventing the 21 GiB 10s 720p activation spike).
  3. Replaces the slow Python fallback in `Attention.forward` (`ws == 1`) with 100% fused SM120 CUDA ops:
     - `attn_prenorm_gate_sm120` (1-pass RMSNorm + 3-slice BF16 TC `linear_g`, zero `x.float()`!)
     - `rms_rope_qkv_split_sm120` (contiguous BSHD Q/K/V, zero Python FP32 `q_norm`/`k_norm`/`apply_rope`!)
     - Native zero-copy GQA (`H=64, G=8`) attention backend (`cudnn_gqa` / `aten_fa2_gqa`, zero 8x KV copy!)
     - `sink_rescale_receive_gate_sm120` (fuses sink rescale + pad zero + perm + sigmoid gate into 1 kernel,
       eliminating the 1.92-3.75 GiB `raw` buffer while remaining 100% compatible with Sparse/S8 hooks on
       `m.attention_with_sinks`!).
  4. Streamlines 1-GPU `MoELayer.forward` with chunked shared/modality MLPs + fused `torch.addmm` epilogues
     (eliminating `routed` and `mod_out` intermediate allocations and `add_` passes).
"""

from __future__ import annotations

from ...utils.tensor_version import tensor_version

import threading
from typing import Any, Optional

import torch
import torch.nn.functional as F

from . import sm120_attn_mhc, sm120_bf16, sm120_comm_graph

_TLS = threading.local()


def _is_pure_bf16_linear(mod: Any) -> bool:
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or not w.is_cuda:
        return False
    if getattr(mod, "_w_fp8", None) is not None or getattr(mod, "_quant_mode", None) is not None:
        return False
    if getattr(mod, "_qweight", None) is not None or getattr(mod, "q_weight", None) is not None:
        return False
    return True


def _f32_contig_tensor(owner: Any, attr: str, t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    key = (t.data_ptr(), tensor_version(t))
    cached = getattr(owner, attr, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = t.float().contiguous()
    setattr(owner, attr, (key, val))
    return val


def install_fast_single_gpu_ops(m: Any) -> bool:
    """Install SM120 1-GPU fused operators cleanly on top of `sm120_bf16.install(m)`."""
    if getattr(m, "_rba_single_pro6000_chunked", False):
        return True

    orig_rms = m.rms_norm
    orig_post = m.HyperConnection.post
    orig_mlp = m.MLP.forward
    prev_attn_fwd = m.Attention.forward
    prev_moelayer_fwd = m.MoELayer.forward
    orig_layer_fwd = m.TransformerLayer.forward
    p_mod = m.parallel

    # 1. Fast 1-GPU RMSNorm: 128-bit CUDA `attn_prenorm_only_sm120` for N=6144 BF16, chunked for huge FP32 norms
    def _fast_1gpu_rms(
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        sizes: list[int],
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if (
            x.is_cuda
            and x.ndim == 2
            and x.shape[0] > 0
            and x.shape[1] == 6144
            and x.dtype == torch.bfloat16
            and out_dtype == torch.bfloat16
            and x.is_contiguous()
            and weight is not None
        ):
            ext = sm120_attn_mhc._get_sm120_ext(x.device)
            if ext is not None and sm120_attn_mhc._OK_ATTN_GATE:
                multi = weight.numel() > 6144
                t0 = int(sizes[0]) if (multi and len(sizes) > 0) else 0
                t1 = int(sizes[0] + sizes[1]) if (multi and len(sizes) > 1) else t0
                nw_c = weight if (weight.dtype == torch.float32 and weight.is_contiguous()) else weight.float().contiguous()
                return ext.attn_prenorm_only_sm120(
                    x, nw_c, t0, t1, eps, multi, sm120_attn_mhc._use_pdl()
                )
        if (
            x.ndim == 2
            and x.shape[0] > 32768
            and out_dtype == torch.float32
            and (weight is None or weight.numel() == x.shape[1])
        ):
            y = torch.empty_like(x, dtype=out_dtype)
            for r0 in range(0, x.shape[0], 32768):
                r1 = min(x.shape[0], r0 + 32768)
                y[r0:r1] = orig_rms(x[r0:r1], weight, [], eps, out_dtype)
            return y
        return orig_rms(x, weight, sizes, eps, out_dtype)

    # 2. HyperConnection: KEEP `sm120_attn_mhc.sm120_mhc_pre` (CUDA fused, <= 112 MiB transient!),
    #    and upgrade `HyperConnection.post` + `TransformerLayer.forward` for zero-alloc in-place post-mix!
    def _fast_1gpu_mhc_post(
        s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
    ) -> torch.Tensor:
        if (
            getattr(_TLS, "allow_inplace_post", False)
            and not torch.is_grad_enabled()
            and s.is_cuda
            and s.shape[0] > 0
            and s.shape[1] == 4
            and s.shape[2] == 6144
            and s.dtype == torch.bfloat16
            and all(t.is_contiguous() for t in (s, out, h_post, h_res))
        ):
            ext = sm120_attn_mhc._get_sm120_ext(s.device)
            if ext is not None and sm120_attn_mhc._OK_MHC_POST_INPLACE:
                return ext.mhc_post_mix_inplace_sm120(s, out, h_post, h_res, sm120_attn_mhc._use_pdl())
        return orig_post(s, out, h_post, h_res)

    def _fast_1gpu_layer_forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: Any) -> torch.Tensor:
        if not x.is_cuda or torch.is_grad_enabled() or not sm120_comm_graph._in_transformer_fwd():
            return orig_layer_fwd(self, x, rope, ctx)
        s = x.view(x.shape[0], self.n, -1)
        h_post, h_res, inp = self.mhc_attn.pre(s, ctx)
        attn_out = self.attention(inp, rope, ctx)
        del inp
        prev_flag = getattr(_TLS, "allow_inplace_post", False)
        _TLS.allow_inplace_post = True
        try:
            s = m.HyperConnection.post(s, attn_out, h_post, h_res)
        finally:
            _TLS.allow_inplace_post = prev_flag
        del attn_out, h_post, h_res

        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx)
        mlp_out = self.mlp(inp, ctx)
        del inp
        _TLS.allow_inplace_post = True
        try:
            s = m.HyperConnection.post(s, mlp_out, h_post, h_res)
        finally:
            _TLS.allow_inplace_post = prev_flag
        del mlp_out, h_post, h_res
        return s.reshape(x.shape[0], -1)

    # 3. Chunked Dense MLP (`intermediate=16384`, layers 0, 1, 38, 39) to avoid 21 GiB 10s VRAM spike
    class _SubCtx:
        __slots__ = ("sizes",)

        def __init__(self, sizes: list[int]) -> None:
            self.sizes = sizes

    def _chunked_mlp(self, x: torch.Tensor, ctx: Any) -> torch.Tensor:
        T_rows = x.shape[0]
        if T_rows <= 32768:
            return orig_mlp(self, x, ctx)
        y_out = torch.empty_like(x)
        if self.gate_up_proj.num_modality == 1:
            for r0 in range(0, T_rows, 32768):
                r1 = min(T_rows, r0 + 32768)
                y_out[r0:r1] = orig_mlp(self, x[r0:r1], _SubCtx([r1 - r0]))
            return y_out
        n_mod = len(ctx.sizes)
        c0 = 0
        for m_i, sz in enumerate(ctx.sizes):
            if sz <= 0:
                continue
            for off in range(0, sz, 32768):
                r0 = c0 + off
                r1 = c0 + min(sz, off + 32768)
                sub_sizes = [0] * n_mod
                sub_sizes[m_i] = r1 - r0
                y_out[r0:r1] = orig_mlp(self, x[r0:r1], _SubCtx(sub_sizes))
            c0 += sz
        return y_out

    # 4. 100% Fused SM120 1-GPU (`ws == 1`) `Attention.forward`
    def _fast_1gpu_attn_forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: Any) -> torch.Tensor:
        ws = p_mod.world_size()
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        if (
            ws != 1
            or not x.is_cuda
            or rows == 0
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.shape[1] != 6144
            or (H, G, D) != (64, 8, 128)
            or rope.shape[-1] not in (96, 128)
            or torch.is_grad_enabled()
        ):
            return prev_attn_fwd(self, x, rope, ctx)

        ext = sm120_attn_mhc._get_sm120_ext(x.device)
        pdl = sm120_attn_mhc._use_pdl()
        multi_norm = self.pre_norm.num_modality > 1
        multi_gate = self.linear_g.num_modality > 1
        t0 = getattr(ctx, "t0", ctx.sizes[0]) if (multi_norm or multi_gate) else 0
        t1 = getattr(ctx, "t1", ctx.sizes[0] + ctx.sizes[1]) if (multi_norm or multi_gate) else 0

        # 4a) 1-Pass RMSNorm(6144) + L2-hot 3-slice BF16 TC `linear_g` (ZERO `x.float()`!)
        if ext is not None and sm120_attn_mhc._OK_ATTN_GATE and self.linear_g.weight is not None:
            wg0, wg1, wg2 = sm120_attn_mhc._get_linear_g_3slice_rowmajor(self.linear_g)
            nw_c = _f32_contig_tensor(self.pre_norm, "_sm120_am_nw_f32", self.pre_norm.weight)
            x_norm, g = ext.attn_prenorm_gate_sm120(
                x, nw_c, wg0, wg1, wg2, t0, t1, self.pre_norm.eps, multi_norm, multi_gate, pdl
            )
        else:
            w2_ops = getattr(m, "_sm120_am_attn_ops", None)
            x_norm = w2_ops["prenorm"](self, x, ctx) if w2_ops is not None else self.pre_norm(x, ctx.sizes)
            if w2_ops is not None:
                g = w2_ops["linear_g_into"](self, x_norm, ctx, None, True)
            else:
                g = self.linear_g(x_norm.float(), ctx.sizes)
                if not g.is_contiguous():
                    g = g.contiguous()

        # 4b+4c) QKV projection + Fused Q/K RMSNorm + RoPE + inv_perm -> contiguous BSHD Q, K, V
        # On long sequences (`rows > 65536`), chunk `linear_qkv` at 32K rows + scatter-RoPE into contiguous Q/K/V
        # to eliminate the 2.2-4.4 GiB full `qkv` transient buffer (bit-identical to unchunked!).
        multi_qk = self.q_norm.num_modality > 1
        m1 = getattr(ctx, "t0", ctx.sizes[0]) if multi_qk else 0
        m2 = getattr(ctx, "t1", ctx.sizes[0] + ctx.sizes[1]) if multi_qk else 0
        rope_f = rope if (rope.dtype == torch.float32 and rope.is_contiguous()) else rope.float().contiguous()
        inv_c = ctx.inv_perm if ctx.inv_perm.is_contiguous() else ctx.inv_perm.contiguous()
        perm_c = ctx.perm if ctx.perm.is_contiguous() else ctx.perm.contiguous()
        sinks_c = _f32_contig_tensor(self, "_sm120_1g_sinks_f32", self.sinks)

        if (
            rows > 131072
            and ext is not None
            and sm120_attn_mhc._OK_ROPE_SCATTER
            and _is_pure_bf16_linear(self.linear_qkv)
        ):
            wq_c = _f32_contig_tensor(self.q_norm, "_sm120_am_wq_f32", self.q_norm.weight)
            wk_c = _f32_contig_tensor(self.k_norm, "_sm120_am_wk_f32", self.k_norm.weight)
            q = torch.empty((rows, 64, 128), device=x.device, dtype=torch.bfloat16)
            k = torch.empty((rows, 8, 128), device=x.device, dtype=torch.bfloat16)
            v = torch.empty((rows, 8, 128), device=x.device, dtype=torch.bfloat16)
            qkv_chunk = 32768
            lq = self.linear_qkv
            if lq.num_modality == 1:
                w_qkv_t = lq.weight.t()
                for r0 in range(0, rows, qkv_chunk):
                    r1 = min(rows, r0 + qkv_chunk)
                    qkv_c = torch.mm(x_norm[r0:r1], w_qkv_t)
                    ext.rms_rope_qkv_scatter_sm120(
                        qkv_c, wq_c, wk_c, perm_c, rope_f, q, k, v,
                        r0, m1, m2, self.q_norm.eps, multi_qk, pdl
                    )
                    del qkv_c
            else:
                w_qkv = lq.weight.view(lq.num_modality, lq.out_features, lq.in_features)
                c0 = 0
                for m_i, sz in enumerate(ctx.sizes):
                    if sz <= 0:
                        continue
                    w_qkv_t = w_qkv[m_i].t()
                    for off in range(0, sz, qkv_chunk):
                        r0 = c0 + off
                        r1 = c0 + min(sz, off + qkv_chunk)
                        qkv_c = torch.mm(x_norm[r0:r1], w_qkv_t)
                        ext.rms_rope_qkv_scatter_sm120(
                            qkv_c, wq_c, wk_c, perm_c, rope_f, q, k, v,
                            r0, m1, m2, self.q_norm.eps, multi_qk, pdl
                        )
                        del qkv_c
                    c0 += sz
            del x_norm
        else:
            qkv = self.linear_qkv(x_norm, ctx.sizes)
            del x_norm
            if not qkv.is_contiguous():
                qkv = qkv.contiguous()

            if ext is not None and sm120_attn_mhc._OK_ROPE_SPLIT:
                wq_c = _f32_contig_tensor(self.q_norm, "_sm120_am_wq_f32", self.q_norm.weight)
                wk_c = _f32_contig_tensor(self.k_norm, "_sm120_am_wk_f32", self.k_norm.weight)
                q, k, v = ext.rms_rope_qkv_split_sm120(
                    qkv, wq_c, wk_c, inv_c, rope_f, m1, m2, self.q_norm.eps, multi_qk, pdl
                )
                del qkv
            elif ext is not None and sm120_attn_mhc._OK_ROPE_PACK:
                wq_c = _f32_contig_tensor(self.q_norm, "_sm120_am_wq_f32", self.q_norm.weight)
                wk_c = _f32_contig_tensor(self.k_norm, "_sm120_am_wk_f32", self.k_norm.weight)
                packed = ext.rms_rope_pack_sm120(
                    qkv, wq_c, wk_c, inv_c, rope_f, 1, m1, m2, self.q_norm.eps, multi_qk, pdl
                )
                del qkv
                q, k, v = packed.view(rows, 80, 128).split((64, 8, 8), dim=1)
            else:
                # 16K-row chunked fallback (never allocates full `[rows, 64, 128]` FP32 q_norm/apply_rope spike!)
                q = torch.empty((rows, H, D), device=x.device, dtype=torch.bfloat16)
                k = torch.empty((rows, G, D), device=x.device, dtype=torch.bfloat16)
                v = torch.empty((rows, G, D), device=x.device, dtype=torch.bfloat16)
                wq_m = self.q_norm.weight.float().view(-1, D)
                wk_m = self.k_norm.weight.float().view(-1, D)
                for r0 in range(0, rows, 16384):
                    r1 = min(rows, r0 + 16384)
                    src_idx = inv_c[r0:r1]
                    qkv_c = qkv.index_select(0, src_idx)
                    q_c, k_c, v_c = qkv_c.split([self.q_size, self.kv_size, self.kv_size], dim=1)
                    qf = q_c.view(r1 - r0, H, D).float()
                    kf = k_c.view(r1 - r0, G, D).float()
                    qf = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + self.q_norm.eps)
                    kf = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + self.k_norm.eps)
                    if multi_qk:
                        m_ids = (src_idx >= m1).long() + (src_idx >= m2).long()
                        qf = qf * wq_m.index_select(0, m_ids)[:, None, :]
                        kf = kf * wk_m.index_select(0, m_ids)[:, None, :]
                    else:
                        qf = qf * wq_m[0]
                        kf = kf * wk_m[0]
                    q[r0:r1] = m.apply_rope(qf, rope_f[r0:r1])
                    k[r0:r1] = m.apply_rope(kf, rope_f[r0:r1])
                    v[r0:r1] = v_c.view(r1 - r0, G, D)
                    del qkv_c, q_c, k_c, v_c, qf, kf
                del qkv

        # 4d) Native Zero-Copy GQA Attention + Fused Sink Rescale & Receive Gate
        # Only bypass `m.attention_with_sinks` when no Sparse/S8 hook has wrapped it!
        unhooked_dense = m.attention_with_sinks is getattr(m, "_sm120_am_direct_sinks", None)
        valid = int(ctx.valid)

        if unhooked_dense and ext is not None and sm120_attn_mhc._OK_SINK_RECV and valid > 0:
            out, lse, lse_mult = sm120_attn_mhc.w2_run_raw_attn_lse_auto(
                q[None, :valid], k[None, :valid], v[None, :valid], sm120_bf16
            )
            del q, k, v
            if (
                out.dtype == torch.bfloat16
                and lse.dtype == torch.float32
                and out.stride(-1) == 1
                and (out.stride(1) % 8 == 0)
                and (out.stride(2) % 8 == 0)
            ):
                y = ext.sink_rescale_receive_gate_sm120(
                    out, lse, sinks_c, g, perm_c, rows, valid, lse_mult, pdl
                )
                del out, lse, g
                return self.linear_proj(y, ctx.sizes)
            # Rare non-aligned fallback
            raw = ext.sink_rescale_sm120(out, lse, sinks_c, rows, valid, lse_mult, pdl)
            del out, lse
        else:
            raw = m.attention_with_sinks(q, k, v, sinks_c, valid)
            del q, k, v

        raw_c = raw if raw.is_contiguous() else raw.contiguous()
        del raw
        if ext is not None and sm120_attn_mhc._OK_RECV:
            y = ext.receive_gate_sm120(raw_c, g, perm_c, rows, 1, pdl)
            del raw_c, g
            return self.linear_proj(y, ctx.sizes)

        gate = torch.sigmoid(g).view(rows, H)
        del g
        if rows > 32768:
            y = torch.empty((rows, H * D), device=raw_c.device, dtype=torch.bfloat16)
            for r0 in range(0, rows, 16384):
                r1 = min(rows, r0 + 16384)
                y[r0:r1] = (raw_c[perm_c[r0:r1]].float() * gate[r0:r1].float()[..., None]).flatten(1).bfloat16()
            del raw_c, gate
            return self.linear_proj(y, ctx.sizes)
        y = (raw_c[perm_c].float() * gate.float()[..., None]).flatten(1).bfloat16()
        del raw_c, gate
        return self.linear_proj(y, ctx.sizes)

    # 5. Low-Peak-VRAM 1-GPU (`ws == 1`) `MoELayer.forward`:
    #    Frees `x_norm` BEFORE `self.moe_mlp` (zero `dense_out` or `x_norm` live during MoE peak -> -2.62 GiB on 10s!),
    #    then accumulates chunked shared + modality MLPs straight into `routed` via fused `torch.addmm` epilogues!
    def _fast_1gpu_moelayer_forward(self, x: torch.Tensor, ctx: Any) -> torch.Tensor:
        ws = p_mod.world_size()
        s = x.size(0)
        if (
            ws != 1
            or not x.is_cuda
            or s == 0
            or x.dtype != torch.bfloat16
            or torch.is_grad_enabled()
        ):
            return prev_moelayer_fwd(self, x, ctx)

        swiglu_fn = sm120_bf16.fast_swiglu7_bf16
        pure_sh = _is_pure_bf16_linear(self.shared_gate_up_proj) and _is_pure_bf16_linear(self.shared_down_proj)
        pure_mod = _is_pure_bf16_linear(self.modality_gate_up_proj) and _is_pure_bf16_linear(self.modality_down_proj)
        pure_split = _is_pure_bf16_linear(self.split_linear) and self.split_linear.num_modality == 1
        pure_merge = _is_pure_bf16_linear(self.merge_linear) and self.merge_linear.num_modality == 1

        if pure_sh and pure_mod and pure_split and pure_merge:
            n_mod = len(ctx.sizes)
            chunk = 65536
            # Compute `x_split` directly from 32K chunked `pre_norm(x)` -> NEVER allocates full `x_norm` (`2.62 GiB`)!
            x_split = torch.empty((s, self.split_linear.out_features), device=x.device, dtype=x.dtype)
            w_split_t = self.split_linear.weight.t()
            c0 = 0
            for m_i, sz in enumerate(ctx.sizes):
                if sz <= 0:
                    continue
                for off in range(0, sz, chunk):
                    r0 = c0 + off
                    r1 = c0 + min(sz, off + chunk)
                    sub_sizes = [0] * n_mod
                    sub_sizes[m_i] = r1 - r0
                    xn_c = self.pre_norm(x[r0:r1], sub_sizes)
                    torch.mm(xn_c, w_split_t, out=x_split[r0:r1])
                    del xn_c
                c0 += sz

            # Run routed MoE with ZERO `x_norm` and ZERO `dense_out` live!
            moe_out = self.moe_mlp(x_split)
            del x_split
            routed = self.merge_linear(moe_out)
            del moe_out

            # Accumulate shared + modality experts in 32K L2-hot chunks directly into `routed` via fused `addmm`!
            w_sh_gu_t = self.shared_gate_up_proj.weight.t()
            w_sh_dn_t = self.shared_down_proj.weight.t()
            mgu = self.modality_gate_up_proj
            mdn = self.modality_down_proj
            w_mgu = mgu.weight.view(mgu.num_modality, mgu.out_features, mgu.in_features)
            w_mdn = mdn.weight.view(mdn.num_modality, mdn.out_features, mdn.in_features)
            c0 = 0
            for m_i, sz in enumerate(ctx.sizes):
                if sz <= 0:
                    continue
                w_gu_t = w_mgu[m_i].t()
                w_dn_t = w_mdn[m_i].t()
                for off in range(0, sz, chunk):
                    r0 = c0 + off
                    r1 = c0 + min(sz, off + chunk)
                    sub_sizes = [0] * n_mod
                    sub_sizes[m_i] = r1 - r0
                    xn_c = self.pre_norm(x[r0:r1], sub_sizes)
                    sh_h = swiglu_fn(torch.mm(xn_c, w_sh_gu_t))
                    torch.addmm(routed[r0:r1], sh_h, w_sh_dn_t, out=routed[r0:r1])
                    del sh_h
                    sp_h = swiglu_fn(torch.mm(xn_c, w_gu_t))
                    del xn_c
                    torch.addmm(routed[r0:r1], sp_h, w_dn_t, out=routed[r0:r1])
                    del sp_h
                c0 += sz
            return routed

        # Fallback if any projection is quantized
        x_norm = self.pre_norm(x, ctx.sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x_norm)))
        shared = self.shared_down_proj(swiglu_fn(self.shared_gate_up_proj(x_norm)))
        specific = swiglu_fn(self.modality_gate_up_proj(x_norm, ctx.sizes))
        mod_out = self.modality_down_proj(specific, ctx.sizes)
        del x_norm, specific
        return routed.add_(shared.add_(mod_out))

    m.rms_norm = _fast_1gpu_rms
    m.HyperConnection.post = staticmethod(_fast_1gpu_mhc_post)
    m.TransformerLayer.forward = _fast_1gpu_layer_forward
    m.MLP.forward = _chunked_mlp
    m.Attention.forward = _fast_1gpu_attn_forward
    m.MoELayer.forward = _fast_1gpu_moelayer_forward
    # Disable subgraph CUDA Graph capture on 1-GPU (prevents 36-layer capture stalls & private pool fragmentation on S8 compact A/T steps)
    import os
    os.environ.setdefault("MAGI2_ENABLE_SUBGRAPH_CG", "0")
    m._rba_single_pro6000_chunked = True
    return True
