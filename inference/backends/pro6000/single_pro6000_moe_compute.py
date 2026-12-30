"""Single-Card RTX PRO 6000 (Blackwell SM120) High-Efficiency MoE Part Compute Engine.

Stage 1: SM120 PDL-fused CUDA bucketing (`moe_bucket_gather_sm120`), vectorized in-place BF16
SwiGLU7 (`swiglu7_bf16_sm120`), and deterministic FP32 weighted combine (`moe_combine_fp32_sm120`)
reusing pre-built `_rba_block_hist` and persistent GPU workspaces.

Stage 2: Native Blackwell SM120 `mxf4nvf4` Tensor Core Grouped MoE directly on `RBA-MAGI-2-NVFP4`
packed `(qweight, scales_swizzled)` pairs (CuTe `32x4x4` scale layout read directly inside the
CUDA kernel with `swizzled_wsf=True` and `g_scale = 1/1024`), completely eliminating
`expand_part_sm120` (saving 3.0 GiB BF16 weight buffer + 2.0 GiB `gate_up` activation buffer +
1.73 TB/step expansion traffic) while fusing Gate+Up+SwiGLU7!

Mode selection via `MAGI2_1GPU_MOE_MODE`:
  - `nvfp4_2s` (default): Native SM120 `mxf4nvf4` with 2-slice residual NVFP4 activations.
  - `nvfp4_1s`:           Native SM120 `mxf4nvf4` with 1-slice W4A4 activations (fastest TC).
  - `bf16_expand`:        Stage 1 BF16 expansion + `F.grouped_mm` fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nvfp4_codec import expand_part_sm120
from .sm120_moe_grouped import (
    BLOCK_S,
    _get_device_caps,
    _get_moe_workspace,
    get_sm120_moe_ext,
)
from .sm120_quant import _get_sm120_cuda_ext


@dataclass
class _NVFP4Scratch:
    g_scale_inv1024: torch.Tensor
    g_scale_inv48: torch.Tensor
    row_offsets: torch.Tensor
    tile_offsets: torch.Tensor


_NVFP4_SCRATCH: dict[int, _NVFP4Scratch] = {}
_LOGGED_MOE_MODE: bool = False
_MOE_TIMING_EVENTS: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
_MOE_TIMING_LAYERS: int = 0


def _get_nvfp4_scratch(device: torch.device, g_total: int) -> _NVFP4Scratch:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sc = _NVFP4_SCRATCH.get(dev_idx)
    need = g_total + 1
    if sc is None:
        sc = _NVFP4Scratch(
            g_scale_inv1024=torch.tensor([1.0 / 1024.0], dtype=torch.float32, device=device),
            g_scale_inv48=torch.tensor([1.0 / 48.0], dtype=torch.float32, device=device),
            row_offsets=torch.empty((need,), dtype=torch.int32, device=device),
            tile_offsets=torch.empty((need,), dtype=torch.int32, device=device),
        )
        _NVFP4_SCRATCH[dev_idx] = sc
    elif sc.row_offsets.numel() < need:
        sc.row_offsets = torch.empty((need,), dtype=torch.int32, device=device)
        sc.tile_offsets = torch.empty((need,), dtype=torch.int32, device=device)
    return sc


@dataclass
class MoELayerComputeCtx:
    moe_sub: nn.Module
    x: torch.Tensor
    probs_c: torch.Tensor
    ids_c: torch.Tensor
    block_hist: Optional[torch.Tensor]
    ws_hist_owned: bool
    device: torch.device
    ext: Any
    qext: Any
    caps: dict[str, bool]
    ws: Any
    cuda_eligible: bool
    nvfp4_native: bool
    nvfp4_two_slice: bool
    E: int
    K: int
    D: int
    F_dim: int
    S: int


def prepare_moe_layer_sm120(
    moe_sub: nn.Module,
    x: torch.Tensor,
    probs: torch.Tensor,
    ids: torch.Tensor,
    device: torch.device,
) -> MoELayerComputeCtx:
    """Prepare zero-copy views & pre-computed `block_hist` once per MoE layer before the 8-part loop."""
    S, lH, D = x.shape
    E = int(moe_sub.num_experts)
    K = int(moe_sub.top_k)
    F_dim = int(moe_sub.d_expert)

    block_hist = getattr(moe_sub, "_rba_block_hist", None)
    ws_hist_owned = bool(getattr(moe_sub, "_rba_ws_hist_owned", False))
    moe_sub._rba_block_hist = None
    moe_sub._rba_ws_hist_owned = False

    caps = _get_device_caps(device)
    ext = get_sm120_moe_ext() if caps["cuda_moe_ok"] else None
    ws = _get_moe_workspace(device)

    mode = os.environ.get("MAGI2_1GPU_MOE_MODE", "nvfp4_2s").strip().lower()
    want_nvfp4 = mode in ("nvfp4", "nvfp4_2s", "nvfp4_1s", "auto")
    two_slice = mode != "nvfp4_1s"

    qext = _get_sm120_cuda_ext(device) if want_nvfp4 else None

    cuda_eligible = (
        ext is not None
        and S > 0
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and lH == 16
        and 1 <= E <= 256
        and 1 <= K <= 8
        and x.stride(2) == 1
        and (D & 7) == 0
        and (x.stride(0) & 7) == 0
        and (x.stride(1) & 7) == 0
    )

    nvfp4_native = (
        cuda_eligible
        and qext is not None
        and hasattr(qext, "build_expert_tile_schedule_sm120")
        and (D % 128) == 0
        and (F_dim % 128) == 0
        and (D % 64) == 0
    )

    if cuda_eligible:
        ids_c = (
            ids
            if (ids.dtype == torch.int32 and ids.stride(1) == K and ids.stride(2) == 1)
            else ids.to(torch.int32).contiguous()
        )
        probs_c = (
            probs
            if (probs.dtype == torch.float32 and probs.stride(1) == K and probs.stride(2) == 1)
            else probs.to(torch.float32).contiguous()
        )
        NB = (S + BLOCK_S - 1) // BLOCK_S
        has_valid_bh = (
            block_hist is not None
            and block_hist.ndim == 3
            and block_hist.shape == (lH, NB, E)
            and block_hist.dtype == torch.int32
            and block_hist.stride(1) == E
            and block_hist.stride(2) == 1
        )
        if not has_valid_bh:
            block_hist = ws.get_block_hist_uninit(lH, NB, E)
            ext.moe_build_block_hist_sm120(ids_c, block_hist, S, K, E)
            ws_hist_owned = True
    else:
        ids_c = ids
        probs_c = probs

    global _LOGGED_MOE_MODE
    if not _LOGGED_MOE_MODE:
        _LOGGED_MOE_MODE = True
        fused_hid = bool(
            nvfp4_native
            and two_slice
            and hasattr(qext, "grouped_nvfp4_gate_up_swiglu7_nvfp4_out")
            and os.environ.get("MAGI2_1GPU_FUSED_HID_NVFP4", "1") != "0"
        )
        print(
            f"[pro6000-moe] mode={mode}, nvfp4_native={nvfp4_native}, "
            f"two_slice={two_slice}, fused_hid_nvfp4={fused_hid}, cuda_eligible={cuda_eligible}, "
            f"nvfp4_chunk_s={os.environ.get('MAGI2_1GPU_NVFP4_CHUNK_S', '32768')}",
            flush=True,
        )

    return MoELayerComputeCtx(
        moe_sub=moe_sub,
        x=x,
        probs_c=probs_c,
        ids_c=ids_c,
        block_hist=block_hist,
        ws_hist_owned=ws_hist_owned,
        device=device,
        ext=ext,
        qext=qext,
        caps=caps,
        ws=ws,
        cuda_eligible=cuda_eligible,
        nvfp4_native=nvfp4_native,
        nvfp4_two_slice=two_slice,
        E=E,
        K=K,
        D=D,
        F_dim=F_dim,
        S=S,
    )


def _run_moe_part_fallback(
    ctx: MoELayerComputeCtx,
    part_j: int,
    gate_bf16: torch.Tensor,
    down_bf16: torch.Tensor,
    y_out: torch.Tensor,
    chunk_tokens: int,
) -> None:
    dev = ctx.device
    h_sl = slice(2 * part_j, 2 * part_j + 2)
    head_offs = torch.arange(2, device=dev, dtype=torch.long)[:, None, None] * ctx.E
    for s0 in range(0, ctx.S, chunk_tokens):
        s1 = min(ctx.S, s0 + chunk_tokens)
        sc = s1 - s0
        x_c = ctx.x[s0:s1, h_sl]
        ids_c = ctx.ids_c[h_sl, s0:s1, :]
        prb_c = ctx.probs_c[h_sl, s0:s1, :]

        e_glob = (ids_c.long() + head_offs).reshape(-1)
        order = torch.argsort(e_glob, stable=True)
        e_sorted = e_glob.index_select(0, order)
        counts = torch.bincount(e_sorted.to(torch.int32), minlength=2 * ctx.E).to(torch.int32)
        ends = counts.cumsum(dim=0, dtype=torch.int32)

        tok_idx = (order // ctx.K) % sc
        hd_idx = order // (sc * ctx.K)
        inp_c = x_c.reshape(sc * 2, ctx.D).index_select(0, tok_idx * 2 + hd_idx).contiguous()

        gu_c = F.grouped_mm(inp_c, gate_bf16.mT, offs=ends)
        del inp_c
        g_p = gu_c[:, : ctx.F_dim].float().clamp(max=7.0)
        u_p = gu_c[:, ctx.F_dim :].float().clamp(-7.0, 7.0)
        hid_c = (g_p * torch.sigmoid(1.702 * g_p) * (1.0 + u_p)).to(torch.bfloat16)
        del gu_c, g_p, u_p

        z_c = F.grouped_mm(hid_c, down_bf16.mT, offs=ends)
        del hid_c

        inv_c = torch.empty_like(order)
        inv_c.scatter_(0, order, torch.arange(order.numel(), device=dev, dtype=order.dtype))
        z_unperm = z_c.index_select(0, inv_c).view(2, sc, ctx.K, ctx.D).float()
        del z_c, inv_c, order
        comb = (z_unperm * prb_c.float().unsqueeze(-1)).sum(dim=2).transpose(0, 1).to(ctx.x.dtype)
        y_out[s0:s1, h_sl].copy_(comb)
        del z_unperm, comb


def _run_moe_part_nvfp4_native(
    ctx: MoELayerComputeCtx,
    part_j: int,
    wu_pair: tuple[torch.Tensor, torch.Tensor],
    wd_pair: tuple[torch.Tensor, torch.Tensor],
    y_out: torch.Tensor,
    chunk_tokens: int,
    on_weights_consumed: Optional[Callable[[], None]],
) -> None:
    """Stage 2: Native SM120 `mxf4nvf4` Tensor Core Grouped MoE directly on swizzled NVFP4 weights."""
    wu_q, wu_sf = wu_pair
    wd_q, wd_sf = wd_pair

    if ctx.S == 0:
        if on_weights_consumed is not None:
            on_weights_consumed()
        return

    env_chunk = os.environ.get("MAGI2_1GPU_NVFP4_CHUNK_S", "").strip()
    raw_chunk = int(env_chunk) if env_chunk else 32768
    chunk_s = max(BLOCK_S, (raw_chunk // BLOCK_S) * BLOCK_S)
    h_base = 2 * part_j
    n_heads = 2
    G_TOTAL = n_heads * ctx.E
    pdl_ok = ctx.caps["pdl_ok"]
    ext = ctx.ext
    qext = ctx.qext
    ws = ctx.ws
    two_slice = ctx.nvfp4_two_slice
    scratch = _get_nvfp4_scratch(ctx.device, G_TOTAL)
    g_scale = scratch.g_scale_inv1024
    g_scale_hid = scratch.g_scale_inv48
    row_offsets = scratch.row_offsets
    tile_offsets = scratch.tile_offsets
    use_fused_hid_nvfp4 = (
        two_slice
        and hasattr(qext, "grouped_nvfp4_gate_up_swiglu7_nvfp4_out")
        and os.environ.get("MAGI2_1GPU_FUSED_HID_NVFP4", "1") != "0"
    )
    assert ctx.block_hist is not None

    for s0 in range(0, ctx.S, chunk_s):
        s1 = min(ctx.S, s0 + chunk_s)
        sc = s1 - s0
        b0 = s0 // BLOCK_S
        b1 = (s1 + BLOCK_S - 1) // BLOCK_S
        M_tok = n_heads * sc * ctx.K

        x_s = ctx.x[s0:s1]
        y_s = y_out[s0:s1]
        ids_s = ctx.ids_c[:, s0:s1, :]
        probs_s = ctx.probs_c[:, s0:s1, :]
        bh_s = ctx.block_hist[:, b0:b1, :]

        _, offsets, bases, gathered, inv, _ = ws.get_expert_buffers(
            G_TOTAL,
            n_heads,
            sc,
            ctx.K,
            ctx.D,
            ctx.F_dim,
            need_hidden=False,
        )

        ext.moe_bucket_gather_sm120(
            x_s,
            ids_s,
            bh_s,
            offsets,
            bases,
            gathered,
            inv,
            h_base,
            n_heads,
            ctx.E,
            ctx.K,
            False,
            ctx.ws_hist_owned,
            pdl_ok,
        )

        qext.build_expert_tile_schedule_sm120(offsets, row_offsets, tile_offsets, 64)
        max_tiles = (M_tok // 64) + G_TOTAL

        aq0, asf0, aq1, asf1, ars = qext.quantize_act_nvfp4_b16(gathered, two_slice)
        if use_fused_hid_nvfp4:
            hq0, hsf0, hq1, hsf1 = qext.grouped_nvfp4_gate_up_swiglu7_nvfp4_out(
                aq0,
                asf0,
                aq1,
                asf1,
                ars,
                wu_q,
                wu_sf,
                g_scale,
                row_offsets,
                tile_offsets,
                0,
                G_TOTAL,
                ctx.F_dim,
                ctx.D,
                max_tiles,
                two_slice,
                True,
            )
            del aq0, asf0, aq1, asf1, ars
            hrs = g_scale_hid
        else:
            hid = qext.grouped_nvfp4_gate_up_swiglu7(
                aq0,
                asf0,
                aq1,
                asf1,
                ars,
                wu_q,
                wu_sf,
                g_scale,
                row_offsets,
                tile_offsets,
                0,
                G_TOTAL,
                ctx.F_dim,
                ctx.D,
                max_tiles,
                two_slice,
                True,
            )
            del aq0, asf0, aq1, asf1, ars
            hq0, hsf0, hq1, hsf1, hrs = qext.quantize_act_nvfp4_b16(hid, two_slice)
            del hid

        out = qext.grouped_nvfp4_down(
            hq0,
            hsf0,
            hq1,
            hsf1,
            hrs,
            wd_q,
            wd_sf,
            g_scale,
            row_offsets,
            tile_offsets,
            0,
            G_TOTAL,
            ctx.D,
            ctx.F_dim,
            max_tiles,
            two_slice,
            True,
        )
        del hq0, hsf0, hq1, hsf1, hrs

        ext.moe_combine_fp32_sm120(out, inv, probs_s, y_s, h_base, n_heads, ctx.K, pdl_ok)
        del out

    if on_weights_consumed is not None:
        on_weights_consumed()


def run_moe_part_sm120(
    ctx: MoELayerComputeCtx,
    part_j: int,
    wu_pair: tuple[torch.Tensor, torch.Tensor],
    wd_pair: tuple[torch.Tensor, torch.Tensor],
    y_out: torch.Tensor,
    chunk_tokens: int,
    *,
    on_weights_consumed: Optional[Callable[[], None]] = None,
) -> None:
    """Execute one 512-expert (2-head) MoE part using Native SM120 NVFP4 (Stage 2/3) or BF16 CUDA (Stage 1)."""
    do_timer = os.environ.get("MAGI2_1GPU_MOE_TIMER", "0") == "1"
    ev0: Optional[torch.cuda.Event] = None
    if do_timer:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev0.record()

    if ctx.nvfp4_native:
        _run_moe_part_nvfp4_native(ctx, part_j, wu_pair, wd_pair, y_out, chunk_tokens, on_weights_consumed)
        if ev0 is not None:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            _MOE_TIMING_EVENTS.append((ev0, ev1))
        return

    dev = ctx.device
    gate_bf16 = expand_part_sm120(wu_pair, dev)
    down_bf16 = expand_part_sm120(wd_pair, dev)
    if on_weights_consumed is not None:
        on_weights_consumed()

    if ctx.S == 0:
        del gate_bf16, down_bf16
        return

    if not ctx.cuda_eligible:
        _run_moe_part_fallback(ctx, part_j, gate_bf16, down_bf16, y_out, chunk_tokens)
        del gate_bf16, down_bf16
        return

    # Chunk size MUST be a multiple of BLOCK_S (128) so `block_hist[:, b0:b1, :]` partitions cleanly!
    chunk_s = max(BLOCK_S, (int(chunk_tokens) // BLOCK_S) * BLOCK_S)
    h_base = 2 * part_j
    n_heads = 2
    G_TOTAL = n_heads * ctx.E
    use_inplace_swiglu = ctx.caps["strided_grouped_mm_ok"] and ctx.caps["cuda_swiglu_ok"]
    use_cuda_swiglu = ctx.caps["cuda_swiglu_ok"]
    pdl_ok = ctx.caps["pdl_ok"]
    ext = ctx.ext
    ws = ctx.ws
    assert ctx.block_hist is not None

    for s0 in range(0, ctx.S, chunk_s):
        s1 = min(ctx.S, s0 + chunk_s)
        sc = s1 - s0
        b0 = s0 // BLOCK_S
        b1 = (s1 + BLOCK_S - 1) // BLOCK_S

        x_s = ctx.x[s0:s1]
        y_s = y_out[s0:s1]
        ids_s = ctx.ids_c[:, s0:s1, :]
        probs_s = ctx.probs_c[:, s0:s1, :]
        bh_s = ctx.block_hist[:, b0:b1, :]

        _, offsets, bases, gathered, inv, hidden_buf = ws.get_expert_buffers(
            G_TOTAL,
            n_heads,
            sc,
            ctx.K,
            ctx.D,
            ctx.F_dim,
            need_hidden=not use_inplace_swiglu,
        )

        ext.moe_bucket_gather_sm120(
            x_s,
            ids_s,
            bh_s,
            offsets,
            bases,
            gathered,
            inv,
            h_base,
            n_heads,
            ctx.E,
            ctx.K,
            False,
            ctx.ws_hist_owned,
            pdl_ok,
        )

        gate_up = F.grouped_mm(gathered, gate_bf16.mT, offs=offsets)

        if use_inplace_swiglu:
            hidden = gate_up[:, : ctx.F_dim]
            ext.swiglu7_bf16_sm120(gate_up, hidden, pdl_ok)
            out = F.grouped_mm(hidden, down_bf16.mT, offs=offsets)
            del hidden, gate_up
        elif use_cuda_swiglu:
            assert hidden_buf is not None
            ext.swiglu7_bf16_sm120(gate_up, hidden_buf, pdl_ok)
            del gate_up
            out = F.grouped_mm(hidden_buf, down_bf16.mT, offs=offsets)
        else:
            g_p = gate_up[:, : ctx.F_dim].float().clamp(max=7.0)
            u_p = gate_up[:, ctx.F_dim :].float().clamp(-7.0, 7.0)
            hidden = (g_p * torch.sigmoid(1.702 * g_p) * (1.0 + u_p)).to(torch.bfloat16)
            del gate_up, g_p, u_p
            out = F.grouped_mm(hidden, down_bf16.mT, offs=offsets)
            del hidden

        ext.moe_combine_fp32_sm120(out, inv, probs_s, y_s, h_base, n_heads, ctx.K, pdl_ok)
        del out

    del gate_bf16, down_bf16
    if ev0 is not None:
        ev1 = torch.cuda.Event(enable_timing=True)
        ev1.record()
        _MOE_TIMING_EVENTS.append((ev0, ev1))


def finish_moe_layer_sm120(ctx: MoELayerComputeCtx) -> None:
    """Mark persistent workspace `block_hist` clean once all 8 parts have reset their slices in-flight."""
    if ctx.cuda_eligible and ctx.ws_hist_owned:
        ctx.ws.mark_block_hist_reset_complete()
    # Release large MoE workspace tensors between layers so they never co-reside with Attention QKV
    # or dense layers (~0.65 GiB at 5s / ~0.78 GiB at 10s saved; PyTorch caching allocator recycles in <5 us).
    if ctx.ws is not None:
        ws = ctx.ws
        ws.probs_buf = None
        ws.ids_buf = None
        ws.block_hist_buf = None
        ws.block_hist_clean = True
        ws.block_hist_dirty_numel = 0
        ws.gathered_buf = None
        ws.inv_buf = None
        ws.hidden_buf = None
    if os.environ.get("MAGI2_1GPU_MOE_TIMER", "0") == "1":
        global _MOE_TIMING_LAYERS
        _MOE_TIMING_LAYERS += 1
        if _MOE_TIMING_LAYERS == 36:
            torch.cuda.synchronize(ctx.device)
            tot_ms = sum(a.elapsed_time(b) for a, b in _MOE_TIMING_EVENTS)
            n_parts = len(_MOE_TIMING_EVENTS)
            pk_gib = torch.cuda.max_memory_allocated(ctx.device) / (1024.0 ** 3)
            cur_gib = torch.cuda.memory_allocated(ctx.device) / (1024.0 ** 3)
            print(
                f"[pro6000-moe-timer] S={ctx.S} nvfp4_native={ctx.nvfp4_native} "
                f"two_slice={ctx.nvfp4_two_slice} parts={n_parts} "
                f"pure_gpu_moe_ms={tot_ms:.1f} ({tot_ms / 1000.0:.2f}s) "
                f"cur_vram={cur_gib:.2f}GiB peak_vram={pk_gib:.2f}GiB",
                flush=True,
            )
            _MOE_TIMING_EVENTS.clear()
            _MOE_TIMING_LAYERS = 0
