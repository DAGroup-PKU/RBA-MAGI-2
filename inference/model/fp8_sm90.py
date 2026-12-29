"""Hopper SM90 native W8A8 FP8 inference for the 40-layer MAGI-2 transformer."""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from inference.infra import parallel
from inference.model.fp8_kernels import (
    gate_perm_bf16,
    gate_perm_quant,
    head_quant_pack,
    lse_sink_pack,
    mhc_proj_splitk,
    mhc_mixed,
    mhc_post,
    moe_dispatch_quant,
    moe_dispatch_prequant,
    moe_reduce,
    moe_unpack_meta,
    qkv_norm_rope_pack,
    quant_gather_pad,
    quant_rows_fp8,
    router_topk,
    router_topk_packed,
    rms_inv,
    rmsnorm_bf16,
    rmsnorm_quant_fp8,
    sinkhorn_mhc,
    swiglu_bf16,
    swiglu_quant,
)
from inference.model.magi2 import (
    Attention,
    CHUNK_TOKENS,
    GroupedLinear,
    HyperConnection,
    MLP,
    MoELayer,
    MultiHeadMoE,
    TransformerLayer,
)

_FP8_MAX = 448.0
_USE_FAST_ACCUM = True

try:
    from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward as _fa2_forward
except Exception:
    _fa2_forward = None

try:
    from hopper import flash_attn_interface as _fa3_interface
    import flash_attn_3_cuda as _fa3_cuda

    _fa3_forward = _fa3_interface._flash_attn_forward
except Exception:
    _fa3_forward = None

_USE_CUDNN_ATTN = hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention")


def _quantize_fp8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if w.numel() > 16 * 1024 * 1024 and w.ndim >= 2:
        row_elems = w[0].numel()
        step = max(1, (16 * 1024 * 1024) // max(row_elems, 1))
        q = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=w.device)
        sc = torch.empty(*w.shape[:-1], 1, dtype=torch.float32, device=w.device)
        for start in range(0, w.shape[0], step):
            end = min(w.shape[0], start + step)
            qi, si = _quantize_fp8_per_row(w[start:end])
            q[start:end].copy_(qi)
            sc[start:end].copy_(si)
        return q, sc
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / _FP8_MAX).to(torch.float32)
    q = (wf / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


quantize_fp8_per_row = _quantize_fp8_per_row


def fp8_w8a8_linear(x: torch.Tensor, qw: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    x_2d = x.reshape(-1, x.shape[-1])
    M, _ = x_2d.shape
    N = qw.shape[0]
    if M == 0:
        return x.new_empty(*x.shape[:-1], N)
    xf = x_2d.float()
    x_scale = (xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / _FP8_MAX).to(torch.float32)
    xq = (xf / x_scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(
        xq,
        qw.t(),
        scale_a=x_scale,
        scale_b=w_scale.view(1, N),
        out_dtype=torch.bfloat16,
        use_fast_accum=_USE_FAST_ACCUM,
    )
    return out.view(*x.shape[:-1], N)


class _FP8PrefetchBundle:
    __slots__ = ("weights", "event")

    def __init__(self, weights: dict[int, torch.Tensor], event: Optional[torch.cuda.Event]) -> None:
        self.weights = weights
        self.event = event

    def wait(self) -> None:
        current = torch.cuda.current_stream()
        if self.event is not None:
            current.wait_event(self.event)
            for tensor in self.weights.values():
                tensor.record_stream(current)


_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}
_WEIGHT_GATHER_GROUP: Optional[dist.ProcessGroup] = None
_MOE_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_MHC_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}


def _comm_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _COMM_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=torch.device("cuda", idx))
        _COMM_STREAMS[idx] = stream
    return stream


def _weight_gather_group() -> Optional[dist.ProcessGroup]:
    global _WEIGHT_GATHER_GROUP
    if parallel.world_size() <= 1:
        return None
    if _WEIGHT_GATHER_GROUP is None:
        _WEIGHT_GATHER_GROUP = dist.new_group(backend="nccl")
    return _WEIGHT_GATHER_GROUP


def _moe_scratch(
    device: torch.device,
    storage_rows: int,
    d: int,
    pos_elems: int,
    num_experts: int,
) -> dict[str, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _MOE_SCRATCH.get(idx)
    if (
        buf is None
        or buf["q"].shape[0] < storage_rows
        or buf["q"].shape[1] != d
        or buf["pos"].numel() < pos_elems
        or buf["starts"].numel() < num_experts
        or buf.get("counts") is None
        or buf["counts"].numel() < num_experts
    ):
        buf = {
            "q": torch.empty((storage_rows, d), dtype=torch.float8_e4m3fn, device=device),
            "s": torch.empty((storage_rows,), dtype=torch.float32, device=device),
            "pos": torch.empty((max(pos_elems, 1),), dtype=torch.int32, device=device),
            "starts": torch.empty((num_experts,), dtype=torch.int32, device=device),
            "ends": torch.empty((num_experts,), dtype=torch.int32, device=device),
            "cursor": torch.empty((num_experts,), dtype=torch.int32, device=device),
            "counts": torch.empty((num_experts,), dtype=torch.int32, device=device),
        }
        _MOE_SCRATCH[idx] = buf
    return buf


def _mhc_scratch(
    device: torch.device,
    rows: int,
    out_rows: int,
    split_k: int,
) -> dict[str, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _MHC_SCRATCH.get(idx)
    need_ph = rows * out_rows * split_k
    need_pss = rows * split_k
    need_h = rows * out_rows
    if (
        buf is None
        or buf["ph"].numel() < need_ph
        or buf["pss"].numel() < need_pss
        or buf["h"].numel() < need_h
        or buf["inv"].numel() < rows
    ):
        buf = {
            "ph": torch.empty((max(need_ph, 1),), dtype=torch.float32, device=device),
            "pss": torch.empty((max(need_pss, 1),), dtype=torch.float32, device=device),
            "h": torch.empty((max(need_h, 1),), dtype=torch.float32, device=device),
            "inv": torch.empty((max(rows, 1),), dtype=torch.float32, device=device),
        }
        _MHC_SCRATCH[idx] = buf
    return buf


class FP8ShardedGroupedLinear(nn.Module):
    def __init__(self, orig: GroupedLinear) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.num_modality = orig.num_modality
        self.total_rows = orig.weight.shape[0]
        ws = parallel.world_size()
        rank = parallel.rank()
        self.ws = ws
        self.shard_rows = (self.total_rows + ws - 1) // ws
        qw, sc = _quantize_fp8_per_row(orig.weight.data)
        pad_rows = self.shard_rows * ws - self.total_rows
        if pad_rows:
            qw = F.pad(qw, (0, 0, 0, pad_rows))
        start = rank * self.shard_rows
        shard = torch.empty(
            (self.shard_rows, self.in_features),
            dtype=torch.float8_e4m3fn,
            device=qw.device,
        )
        shard.copy_(qw[start : start + self.shard_rows])
        self.register_buffer("qw_shard", shard)
        self.register_buffer("sc_full", sc)

    def _gather_sync(self) -> torch.Tensor:
        if self.ws == 1:
            return self.qw_shard[: self.total_rows].contiguous()
        out = torch.empty(
            (self.ws * self.shard_rows, self.in_features),
            dtype=torch.uint8,
            device=self.qw_shard.device,
        )
        dist.all_gather_into_tensor(out, self.qw_shard.view(torch.uint8), group=_weight_gather_group())
        return out[: self.total_rows].view(torch.float8_e4m3fn)

    def _prefetch(self, stream: torch.cuda.Stream) -> torch.Tensor:
        if self.ws == 1:
            return self.qw_shard
        out = torch.empty(
            (self.ws * self.shard_rows, self.in_features),
            dtype=torch.uint8,
            device=self.qw_shard.device,
        )
        out.record_stream(stream)
        with torch.cuda.stream(stream):
            dist.all_gather_into_tensor(out, self.qw_shard.view(torch.uint8), group=_weight_gather_group())
        return out

    def forward_prequant(
        self,
        xq: torch.Tensor,
        xscale: torch.Tensor,
        sizes: Optional[list[int]] = None,
        full_qw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if full_qw is None:
            qw = self._gather_sync()
        elif full_qw.dtype == torch.uint8:
            qw = full_qw[: self.total_rows].view(torch.float8_e4m3fn)
        else:
            qw = full_qw[: self.total_rows]
        M = xq.shape[0]
        N = self.out_features
        if self.num_modality == 1:
            return torch._scaled_mm(
                xq,
                qw.t(),
                scale_a=xscale.view(M, 1),
                scale_b=self.sc_full.view(1, N),
                out_dtype=torch.bfloat16,
                use_fast_accum=_USE_FAST_ACCUM,
            )
        qw_m = qw.view(self.num_modality, N, self.in_features)
        sc_m = self.sc_full.view(self.num_modality, N, 1)
        out = torch.empty((M, N), dtype=torch.bfloat16, device=xq.device)
        start = 0
        for i, n in enumerate(sizes):
            if n:
                end = start + n
                out[start:end] = torch._scaled_mm(
                    xq[start:end],
                    qw_m[i].t(),
                    scale_a=xscale[start:end].view(n, 1),
                    scale_b=sc_m[i].view(1, N),
                    out_dtype=torch.bfloat16,
                    use_fast_accum=_USE_FAST_ACCUM,
                )
                start = end
        return out

    def forward(
        self,
        x: torch.Tensor,
        sizes: Optional[list[int]] = None,
        full_qw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        xq, xscale = quant_rows_fp8(x)
        return self.forward_prequant(xq, xscale, sizes, full_qw)


class BF16ShardedGroupedLinear(nn.Module):
    def __init__(self, orig: GroupedLinear) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.num_modality = orig.num_modality
        weight = orig.weight.data
        self.total_rows = weight.shape[0]
        ws = parallel.world_size()
        rank = parallel.rank()
        self.ws = ws
        self.shard_rows = (self.total_rows + ws - 1) // ws
        start = rank * self.shard_rows
        valid_rows = max(0, min(self.shard_rows, self.total_rows - start))
        shard = torch.empty(
            (self.shard_rows, self.in_features),
            dtype=torch.bfloat16,
            device=weight.device,
        )
        if valid_rows:
            shard[:valid_rows].copy_(weight[start : start + valid_rows])
        if valid_rows < self.shard_rows:
            shard[valid_rows:].zero_()
        self.register_buffer("w_shard", shard)

    def _gather_sync(self) -> torch.Tensor:
        if self.ws == 1:
            return self.w_shard[: self.total_rows]
        out = torch.empty(
            (self.ws * self.shard_rows, self.in_features),
            dtype=torch.bfloat16,
            device=self.w_shard.device,
        )
        dist.all_gather_into_tensor(out, self.w_shard, group=_weight_gather_group())
        return out[: self.total_rows]

    def _prefetch(self, stream: Optional[torch.cuda.Stream]) -> torch.Tensor:
        if self.ws == 1:
            return self.w_shard
        if stream is None:
            return self._gather_sync()
        out = torch.empty(
            (self.ws * self.shard_rows, self.in_features),
            dtype=torch.bfloat16,
            device=self.w_shard.device,
        )
        out.record_stream(stream)
        with torch.cuda.stream(stream):
            dist.all_gather_into_tensor(out, self.w_shard, group=_weight_gather_group())
        return out

    def forward(
        self,
        x: torch.Tensor,
        sizes: Optional[list[int]] = None,
        full_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        weight = self._gather_sync() if full_weight is None else full_weight[: self.total_rows]
        if self.num_modality == 1:
            return F.linear(x, weight)
        weight = weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty((x.shape[0], self.out_features))
        start = 0
        for i, count in enumerate(sizes):
            if count:
                end = start + count
                torch.mm(x[start:end], weight[i].t(), out=out[start:end])
                start = end
        return out


class FP8MultiHeadMoE(nn.Module):
    def __init__(self, orig: MultiHeadMoE) -> None:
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
        self.register_buffer("router_weight", orig.router.weight.detach().contiguous())
        self.register_buffer("router_bias", orig.router.expert_bias.detach().contiguous())
        q_gu, s_gu = _quantize_fp8_per_row(orig.W_gate_up.data)
        q_dn, s_dn = _quantize_fp8_per_row(orig.W_down.data)
        self.register_buffer("W_gate_up_q", q_gu)
        self.register_buffer("W_gate_up_s", s_gu.squeeze(-1).contiguous())
        self.register_buffer("W_down_q", q_dn)
        self.register_buffer("W_down_s", s_dn.squeeze(-1).contiguous())

    def _route_local(self, x: torch.Tensor, meta_out: torch.Tensor, meta_stride: int) -> None:
        H, E = self.padded_heads, self.num_experts
        gate = self.router_weight.view(H, E, self.d_head)
        logits = torch.bmm(x.transpose(0, 1).float(), gate.transpose(1, 2))
        router_topk_packed(
            logits,
            self.router_bias[: H * E].view(H, E),
            self.top_k,
            self.route_scale,
            self.local_heads,
            meta_out,
            meta_stride,
        )

    def _experts(
        self,
        xq: torch.Tensor,
        xscale: torch.Tensor,
        probs: torch.Tensor,
        ids: torch.Tensor,
    ) -> torch.Tensor:
        S, lH, d = xq.shape
        E = self.num_experts
        out = torch.empty((S, lH, d), dtype=torch.bfloat16, device=xq.device)
        for h in range(lH):
            if self.head_start + h >= self.num_heads:
                out[:, h].zero_()
                continue
            e0 = h * E
            e1 = e0 + E
            gate_up_q = self.W_gate_up_q[e0:e1].transpose(-1, -2)
            gate_up_s = self.W_gate_up_s[e0:e1]
            down_q = self.W_down_q[e0:e1].transpose(-1, -2)
            down_s = self.W_down_s[e0:e1]
            for chunk_start in range(0, S, CHUNK_TOKENS):
                chunk_end = min(S, chunk_start + CHUNK_TOKENS)
                m = chunk_end - chunk_start
                M = m * self.top_k
                storage = M + 15 * E
                scratch = _moe_scratch(xq.device, storage, d, M, E)
                xq_chunk = xq[chunk_start:chunk_end]
                xs_chunk = xscale[chunk_start:chunk_end]
                ids_chunk = ids[h, chunk_start:chunk_end]
                probs_chunk = probs[h, chunk_start:chunk_end]
                xq_pad, sa_pad, pos_by_assign, offs = moe_dispatch_prequant(
                    xq_chunk, xs_chunk, ids_chunk, h, E, scratch
                )
                gu = torch._scaled_grouped_mm(
                    xq_pad,
                    gate_up_q,
                    scale_a=sa_pad,
                    scale_b=gate_up_s,
                    offs=offs,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=_USE_FAST_ACCUM,
                )
                hq, hs = swiglu_quant(gu, offs[-1:])
                del gu, xq_pad, sa_pad
                y_pad = torch._scaled_grouped_mm(
                    hq,
                    down_q,
                    scale_a=hs,
                    scale_b=down_s,
                    offs=offs,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=_USE_FAST_ACCUM,
                )
                del hq, hs
                moe_reduce(y_pad, pos_by_assign, probs_chunk, out[chunk_start:chunk_end], h)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.shape[0]
        H, d = self.padded_heads, self.d_head
        if H > self.num_heads:
            heads = torch.cat(
                [x.view(s, self.num_heads, d), x.new_zeros(s, H - self.num_heads, d)], dim=1
            )
        else:
            heads = x.view(s, H, d)
        ws = parallel.world_size()
        lH = self.local_heads
        meta_stride = 1 + 2 * self.top_k
        q_send, meta_send = head_quant_pack(heads, ws, self.top_k)
        self._route_local(heads, meta_send, meta_stride)
        del heads
        if ws > 1:
            q_recv = torch.empty_like(q_send)
            dist.all_to_all_single(q_recv.view(torch.uint8), q_send.view(torch.uint8))
            meta_recv = torch.empty_like(meta_send)
            dist.all_to_all_single(meta_recv, meta_send)
        else:
            q_recv, meta_recv = q_send, meta_send
        del q_send, meta_send
        S = ws * s
        q_global = q_recv.reshape(S, lH, d)
        xs_global = torch.empty((S, lH), dtype=torch.float32, device=x.device)
        ids_global = torch.empty((lH, S, self.top_k), dtype=torch.int32, device=x.device)
        probs_global = torch.empty((lH, S, self.top_k), dtype=torch.float32, device=x.device)
        moe_unpack_meta(
            meta_recv,
            xs_global,
            ids_global,
            probs_global,
            s,
            ws,
            lH,
            self.top_k,
            meta_stride,
        )
        del q_recv, meta_recv
        out = self._experts(q_global, xs_global, probs_global, ids_global)
        out = parallel.head_to_seq(out)
        return out[:, : self.num_heads].reshape(s, -1)


def _run_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    global _USE_CUDNN_ATTN
    if _fa3_forward is not None:
        out, lse, *_ = _fa3_forward(
            q,
            k,
            v,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            scale,
            False,
            window_size=(-1, -1),
            sink_token_length=0,
            softcap=0.0,
            rotary_interleaved=True,
            num_splits=1,
            pack_gqa=None,
            sm_margin=0,
        )
        return out[0], lse[0]
    if _USE_CUDNN_ATTN:
        try:
            out, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                None,
                True,
                0.0,
                False,
                False,
                scale=scale,
            )
            return out[0].transpose(0, 1), lse[0]
        except Exception:
            _USE_CUDNN_ATTN = False
    out, lse, _, _ = _fa2_forward(q, k, v, 0.0, scale, False, -1, -1, 0.0, None, False)
    return out[0], lse[0]


def _ctx_perm_i32(ctx) -> tuple[torch.Tensor, torch.Tensor]:
    perm = getattr(ctx, "_perm_i32", None)
    if perm is None:
        perm = ctx.perm.to(torch.int32)
        inv_perm = ctx.inv_perm.to(torch.int32)
        ctx._perm_i32 = perm
        ctx._inv_perm_i32 = inv_perm
    return perm, ctx._inv_perm_i32


class FP8Attention(nn.Module):
    def __init__(self, orig: Attention, use_fp8_dense: bool = True) -> None:
        super().__init__()
        self.num_heads_q = orig.num_heads_q
        self.num_heads_kv = orig.num_heads_kv
        self.head_dim = orig.head_dim
        self.q_size = orig.q_size
        self.kv_size = orig.kv_size
        self.pre_norm = orig.pre_norm
        self.linear_g = orig.linear_g
        self.q_norm = orig.q_norm
        self.k_norm = orig.k_norm
        self.sinks = orig.sinks
        self._use_fp8_dense = use_fp8_dense
        linear_cls = FP8ShardedGroupedLinear if use_fp8_dense else BF16ShardedGroupedLinear
        self.linear_qkv = linear_cls(orig.linear_qkv)
        self.linear_proj = linear_cls(orig.linear_proj)
        self._fp8_prefetch_hook = None

    def _weight_modules(self) -> list[nn.Module]:
        return [self.linear_qkv, self.linear_proj]

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx,
        fp8_bundle: Optional[dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        ws = parallel.world_size()
        rank = parallel.rank()
        n = self.pre_norm.num_modality
        qkv_weight = None if fp8_bundle is None else fp8_bundle.get(id(self.linear_qkv))
        if self._use_fp8_dense:
            xq, xs, x_norm = rmsnorm_quant_fp8(
                x,
                self.pre_norm.weight,
                ctx.sizes,
                n,
                self.pre_norm.eps,
                out_bf16=True,
            )
            g = self.linear_g(x_norm.float(), ctx.sizes)
            del x_norm
            qkv = self.linear_qkv.forward_prequant(xq, xs, ctx.sizes, qkv_weight)
            del xq, xs
        else:
            x_norm = rmsnorm_bf16(x, self.pre_norm.weight, ctx.sizes, n, self.pre_norm.eps)
            g = self.linear_g(x_norm.float(), ctx.sizes)
            qkv = self.linear_qkv(x_norm, ctx.sizes, qkv_weight)
            del x_norm
        perm32, inv_perm32 = _ctx_perm_i32(ctx)
        q_send, kv_send = qkv_norm_rope_pack(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            rope,
            inv_perm32,
            ctx.sizes,
            self.num_heads_q,
            self.num_heads_kv,
            self.head_dim,
            ws,
        )
        del qkv
        if ws > 1:
            q_recv = torch.empty_like(q_send)
            dist.all_to_all_single(q_recv, q_send)
            kv_recv = torch.empty_like(kv_send)
            dist.all_to_all_single(kv_recv, kv_send)
        else:
            q_recv = q_send
            kv_recv = kv_send
        del q_send, kv_send
        if self._fp8_prefetch_hook is not None:
            self._fp8_prefetch_hook()
        s_global = q_recv.shape[0] * q_recv.shape[1]
        q_local = self.num_heads_q // ws
        kv_local = self.num_heads_kv // ws
        valid = ctx.valid
        q4 = q_recv.view(1, s_global, q_local, self.head_dim)[:, :valid]
        kv4 = kv_recv.view(s_global, 2 * kv_local, self.head_dim)
        k4 = kv4[:, :kv_local, :].contiguous().view(1, s_global, kv_local, self.head_dim)[:, :valid]
        v4 = kv4[:, kv_local:, :].contiguous().view(1, s_global, kv_local, self.head_dim)[:, :valid]
        del kv_recv
        out, lse = _run_attention(q4, k4, v4, self.head_dim**-0.5)
        del q_recv, k4, v4
        sinks = self.sinks.chunk(ws, dim=-1)[rank]
        attn_send = lse_sink_pack(out, lse, sinks, valid, ws, s_global)
        del out, lse
        if ws > 1:
            attn_recv = torch.empty_like(attn_send)
            dist.all_to_all_single(attn_recv, attn_send)
        else:
            attn_recv = attn_send
        del attn_send
        proj_weight = None if fp8_bundle is None else fp8_bundle.get(id(self.linear_proj))
        if self._use_fp8_dense:
            proj_q, proj_s = gate_perm_quant(attn_recv, g, perm32, q_local, self.head_dim)
            del attn_recv, g
            return self.linear_proj.forward_prequant(proj_q, proj_s, ctx.sizes, proj_weight)
        proj = gate_perm_bf16(attn_recv, g, perm32, q_local, self.head_dim)
        del attn_recv, g
        return self.linear_proj(proj, ctx.sizes, proj_weight)


class FP8MLP(nn.Module):
    def __init__(self, orig: MLP, use_fp8_dense: bool = True) -> None:
        super().__init__()
        self.pre_norm = orig.pre_norm
        self._use_fp8_dense = use_fp8_dense
        linear_cls = FP8ShardedGroupedLinear if use_fp8_dense else BF16ShardedGroupedLinear
        self.gate_up_proj = linear_cls(orig.gate_up_proj)
        self.down_proj = linear_cls(orig.down_proj)

    def _weight_modules(self) -> list[nn.Module]:
        return [self.gate_up_proj, self.down_proj]

    def forward(
        self,
        x: torch.Tensor,
        ctx,
        fp8_bundle: Optional[dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if not self._use_fp8_dense:
            x_norm = rmsnorm_bf16(
                x,
                self.pre_norm.weight,
                ctx.sizes,
                self.pre_norm.num_modality,
                self.pre_norm.eps,
            )
            gu = self.gate_up_proj(
                x_norm,
                ctx.sizes,
                None if fp8_bundle is None else fp8_bundle.get(id(self.gate_up_proj)),
            )
            del x_norm
            hidden = swiglu_bf16(gu)
            del gu
            return self.down_proj(
                hidden,
                ctx.sizes,
                None if fp8_bundle is None else fp8_bundle.get(id(self.down_proj)),
            )
        xq, xs, _ = rmsnorm_quant_fp8(
            x,
            self.pre_norm.weight,
            ctx.sizes,
            self.pre_norm.num_modality,
            self.pre_norm.eps,
        )
        gu = self.gate_up_proj.forward_prequant(
            xq,
            xs,
            ctx.sizes,
            None if fp8_bundle is None else fp8_bundle.get(id(self.gate_up_proj)),
        )
        del xq, xs
        hidden_q, hidden_s = swiglu_quant(gu)
        del gu
        return self.down_proj.forward_prequant(
            hidden_q,
            hidden_s,
            ctx.sizes,
            None if fp8_bundle is None else fp8_bundle.get(id(self.down_proj)),
        )


class FP8MoELayer(nn.Module):
    def __init__(self, orig: MoELayer, use_fp8_dense: bool = True) -> None:
        super().__init__()
        self.pre_norm = orig.pre_norm
        self._use_fp8_dense = use_fp8_dense
        linear_cls = FP8ShardedGroupedLinear if use_fp8_dense else BF16ShardedGroupedLinear
        self.split_linear = linear_cls(orig.split_linear)
        self.merge_linear = linear_cls(orig.merge_linear)
        self.moe_mlp = FP8MultiHeadMoE(orig.moe_mlp)
        self.shared_gate_up_proj = linear_cls(orig.shared_gate_up_proj)
        self.shared_down_proj = linear_cls(orig.shared_down_proj)
        self.modality_gate_up_proj = linear_cls(orig.modality_gate_up_proj)
        self.modality_down_proj = linear_cls(orig.modality_down_proj)

    def _weight_modules(self) -> list[nn.Module]:
        return [
            self.split_linear,
            self.merge_linear,
            self.shared_gate_up_proj,
            self.shared_down_proj,
            self.modality_gate_up_proj,
            self.modality_down_proj,
        ]

    def forward(
        self,
        x: torch.Tensor,
        ctx,
        fp8_bundle: Optional[dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if not self._use_fp8_dense:
            x_norm = rmsnorm_bf16(
                x,
                self.pre_norm.weight,
                ctx.sizes,
                self.pre_norm.num_modality,
                self.pre_norm.eps,
            )
            split = self.split_linear(
                x_norm,
                None,
                None if fp8_bundle is None else fp8_bundle.get(id(self.split_linear)),
            )
            routed_mid = self.moe_mlp(split)
            del split
            routed = self.merge_linear(
                routed_mid,
                None,
                None if fp8_bundle is None else fp8_bundle.get(id(self.merge_linear)),
            )
            del routed_mid
            sgu = self.shared_gate_up_proj(
                x_norm,
                None,
                None if fp8_bundle is None else fp8_bundle.get(id(self.shared_gate_up_proj)),
            )
            shared_hidden = swiglu_bf16(sgu)
            del sgu
            shared = self.shared_down_proj(
                shared_hidden,
                None,
                None if fp8_bundle is None else fp8_bundle.get(id(self.shared_down_proj)),
            )
            del shared_hidden
            mgu = self.modality_gate_up_proj(
                x_norm,
                ctx.sizes,
                None if fp8_bundle is None else fp8_bundle.get(id(self.modality_gate_up_proj)),
            )
            del x_norm
            specific_hidden = swiglu_bf16(mgu)
            del mgu
            specific = self.modality_down_proj(
                specific_hidden,
                ctx.sizes,
                None if fp8_bundle is None else fp8_bundle.get(id(self.modality_down_proj)),
            )
            del specific_hidden
            specific.add_(shared)
            routed.add_(specific)
            return routed
        xq, xs, _ = rmsnorm_quant_fp8(
            x,
            self.pre_norm.weight,
            ctx.sizes,
            self.pre_norm.num_modality,
            self.pre_norm.eps,
        )
        split = self.split_linear.forward_prequant(
            xq,
            xs,
            None,
            None if fp8_bundle is None else fp8_bundle.get(id(self.split_linear)),
        )
        routed_mid = self.moe_mlp(split)
        del split
        routed_q, routed_s = quant_rows_fp8(routed_mid)
        del routed_mid
        routed = self.merge_linear.forward_prequant(
            routed_q,
            routed_s,
            None,
            None if fp8_bundle is None else fp8_bundle.get(id(self.merge_linear)),
        )
        del routed_q, routed_s
        sgu = self.shared_gate_up_proj.forward_prequant(
            xq,
            xs,
            None,
            None if fp8_bundle is None else fp8_bundle.get(id(self.shared_gate_up_proj)),
        )
        shared_q, shared_s = swiglu_quant(sgu)
        del sgu
        shared = self.shared_down_proj.forward_prequant(
            shared_q,
            shared_s,
            None,
            None if fp8_bundle is None else fp8_bundle.get(id(self.shared_down_proj)),
        )
        del shared_q, shared_s
        mgu = self.modality_gate_up_proj.forward_prequant(
            xq,
            xs,
            ctx.sizes,
            None if fp8_bundle is None else fp8_bundle.get(id(self.modality_gate_up_proj)),
        )
        del xq, xs
        specific_q, specific_s = swiglu_quant(mgu)
        del mgu
        specific = self.modality_down_proj.forward_prequant(
            specific_q,
            specific_s,
            ctx.sizes,
            None if fp8_bundle is None else fp8_bundle.get(id(self.modality_down_proj)),
        )
        specific.add_(shared)
        routed.add_(specific)
        return routed


class FP8HyperConnection(nn.Module):
    def __init__(self, orig: HyperConnection) -> None:
        super().__init__()
        self.n = orig.n
        self.num_modality = orig.proj.num_modality
        self.SINKHORN_ITERS = orig.SINKHORN_ITERS
        self.EPS = orig.EPS
        self.bias = orig.bias
        weight = orig.proj.weight.detach()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        out_rows = weight.shape[0] // self.num_modality
        self.out_rows = out_rows
        whi = weight.to(torch.bfloat16)
        wlo = (weight - whi.float()).to(torch.bfloat16)
        if self.num_modality == 1:
            whi = whi.t().contiguous()
            wlo = wlo.t().contiguous()
        else:
            whi = whi.view(self.num_modality, out_rows, -1).transpose(1, 2).contiguous()
            wlo = wlo.view(self.num_modality, out_rows, -1).transpose(1, 2).contiguous()
        self.register_buffer("proj_hi", whi)
        self.register_buffer("proj_lo", wlo)

    def pre(self, s: torch.Tensor, ctx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows, n, hidden = s.shape
        flat = s.view(rows, n * hidden)
        split_k = 16 if rows <= 2048 else 8
        split_k = min(split_k, max(1, (n * hidden) // 128))
        buf = _mhc_scratch(s.device, rows, self.out_rows, split_k)
        ph = buf["ph"][: rows * self.out_rows * split_k].view(rows, self.out_rows, split_k)
        pss = buf["pss"][: rows * split_k].view(rows, split_k)
        h_raw = buf["h"][: rows * self.out_rows].view(rows, self.out_rows)
        inv_rms = buf["inv"][:rows]
        if self.num_modality == 1:
            mhc_proj_splitk(flat, self.proj_hi, self.proj_lo, ph, pss, h_raw, inv_rms, split_k)
        else:
            start = 0
            for i, count in enumerate(ctx.sizes):
                if count:
                    end = start + count
                    mhc_proj_splitk(
                        flat[start:end],
                        self.proj_hi[i],
                        self.proj_lo[i],
                        ph[start:end],
                        pss[start:end],
                        h_raw[start:end],
                        inv_rms[start:end],
                        split_k,
                    )
                    start = end
        h_post, h_res, pre_w = sinkhorn_mhc(
            h_raw, inv_rms, self.bias, shape=n, iters=self.SINKHORN_ITERS, eps=self.EPS
        )
        mixed = mhc_mixed(s, pre_w)
        return h_post, h_res, mixed

    def post(
        self,
        s: torch.Tensor,
        out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        return mhc_post(s, out, h_post, h_res)


def _prefetch_layer(layer: nn.Module, stream: Optional[torch.cuda.Stream]) -> Optional[_FP8PrefetchBundle]:
    modules = getattr(layer, "_fp8_weight_modules", None)
    if modules is None:
        return None
    if stream is None:
        return _FP8PrefetchBundle({id(m): m._gather_sync() for m in modules}, None)
    stream.wait_stream(torch.cuda.current_stream())
    weights: dict[int, torch.Tensor] = {}
    for module in modules:
        weights[id(module)] = module._prefetch(stream)
    event = torch.cuda.Event()
    event.record(stream)
    return _FP8PrefetchBundle(weights, event)


def run_fp8_layers(layers, hidden: torch.Tensor, rope: torch.Tensor, ctx) -> torch.Tensor:
    if not layers:
        return hidden
    ws = parallel.world_size()
    if ws > 1:
        _weight_gather_group()
    stream = _comm_stream(hidden.device) if ws > 1 else None
    current = _prefetch_layer(layers[0], stream)
    num_layers = len(layers)
    for i, layer in enumerate(layers):
        nxt = None
        attention = getattr(layer, "attention", None)
        if i + 1 < num_layers and isinstance(attention, FP8Attention):
            next_layer = layers[i + 1]

            def _prefetch_next(next_layer=next_layer):
                nonlocal nxt
                nxt = _prefetch_layer(next_layer, stream)

            attention._fp8_prefetch_hook = _prefetch_next
        elif isinstance(attention, FP8Attention):
            attention._fp8_prefetch_hook = None
        if current is not None:
            current.wait()
            hidden = layer(hidden, rope, ctx, current.weights)
        else:
            hidden = layer(hidden, rope, ctx)
        if isinstance(attention, FP8Attention):
            attention._fp8_prefetch_hook = None
        if i + 1 < num_layers and nxt is None:
            nxt = _prefetch_layer(layers[i + 1], stream)
        current = nxt
    return hidden


_FP8_DENSE_LAYERS = frozenset(range(4, 38))


def quantize_layer_fp8_(layer: nn.Module, use_fp8_dense: Optional[bool] = None) -> nn.Module:
    if isinstance(layer, TransformerLayer):
        if isinstance(layer.attention, FP8Attention):
            return layer
        if use_fp8_dense is None:
            layer_idx = getattr(layer, "layer_idx", None)
            use_fp8_dense = layer_idx is None or layer_idx in _FP8_DENSE_LAYERS
        layer.attention = FP8Attention(layer.attention, use_fp8_dense=use_fp8_dense)
        if isinstance(layer.mlp, MoELayer):
            layer.mlp = FP8MoELayer(layer.mlp, use_fp8_dense=use_fp8_dense)
        elif isinstance(layer.mlp, MLP):
            layer.mlp = FP8MLP(layer.mlp, use_fp8_dense=use_fp8_dense)
        if isinstance(layer.mhc_attn, HyperConnection):
            layer.mhc_attn = FP8HyperConnection(layer.mhc_attn)
        if isinstance(layer.mhc_mlp, HyperConnection):
            layer.mhc_mlp = FP8HyperConnection(layer.mhc_mlp)
        layer._fp8_weight_modules = layer.attention._weight_modules() + layer.mlp._weight_modules()
        return layer
    for name, child in list(layer.named_children()):
        if isinstance(child, MultiHeadMoE):
            setattr(layer, name, FP8MultiHeadMoE(child))
        elif (
            isinstance(child, GroupedLinear)
            and child.weight.dtype == torch.bfloat16
            and child.in_features % 16 == 0
        ):
            setattr(layer, name, BF16ShardedGroupedLinear(child))
        else:
            quantize_layer_fp8_(child)
    return layer
