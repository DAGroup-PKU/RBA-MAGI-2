"""PRO 6000 (SM120) MAGI-2 integration for ``IntervalCacheEngine``.

Supports:
  * Exact interval-keyed residual caching across 40 MAGI-2 layers (variable Fn/Bn, active_block_indices, whole-step skip).
  * Two audio handling modes:
      - ``full_kv`` (default): audio/text tokens run EVERY layer of EVERY step by attending against cached video KV
        (works on SM120 NVFP4, FP8, BF16, and stacks cleanly on top of SM120 sparse attention).
      - ``shared_residual``: video and audio skip gaps together, using separate ``IntervalCacheEngine`` instances with
        separate sigma/lambda coordinates (video shift=7.0, audio shift=3.0) and separate extrapolation coefficients.
  * Optional Euler secant velocity error feedback (``feedback > 0``).
  * Configurable residual storage: ``gpu_bf16`` (default), ``gpu_fp32``, ``cpu_pinned``.
  * Built-in schedule library including ``B`` (full dense), ``S8`` (<=352 video layers), and ``W`` (<=440 video layers).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any, Callable, Optional, Sequence

try:
    from .magi_interval_cache import (
        IntervalCacheEngine,
        StepPlan,
        _Hist,
        active,
        full,
        partial,
        plan_blocks,
        skip,
    )
except ImportError:
    from magi_interval_cache import (
        IntervalCacheEngine,
        StepPlan,
        _Hist,
        active,
        full,
        partial,
        plan_blocks,
        skip,
    )


# ---------------------------------------------------------------------------
# Schedule coordinates & structural candidate catalog (40L x 16 steps)
# ---------------------------------------------------------------------------


def shifted_sigmas(steps: int, shift: float) -> list[float]:
    """MAGI-2 shifted flow-matching sigma schedule (t_0=1.0 -> t_steps=0.0)."""
    out = []
    for i in range(steps + 1):
        u = 1.0 - (i / float(steps))
        out.append(float(shift * u / (1.0 + (shift - 1.0) * u)))
    return out


def lambda_coords(steps: int, shift: float, eps: float = 1e-4) -> list[float]:
    """Log-SNR / lambda coordinate ``log((1 - sigma) / sigma)`` for the first ``steps`` denoising evaluations."""
    sigs = shifted_sigmas(steps, shift)
    coords = []
    for i in range(steps):
        s = min(1.0 - eps, max(eps, sigs[i]))
        coords.append(math.log((1.0 - s) / s))
    return coords


@dataclass(frozen=True)
class CacheCandidate:
    name: str
    budget_tier: str  # "dense" | "s8_352" | "w_440"
    plans: tuple[StepPlan, ...]
    order: int = 0
    video_coef: float = 0.0
    audio_coef: float = 0.0
    max_ratio: float = 1.5
    audio_mode: str = "full_kv"  # "full_kv" | "shared_residual"
    storage: str = "gpu_bf16"    # "gpu_bf16" | "gpu_fp32" | "cpu_pinned"
    feedback: float = 0.0        # optional S8 Euler secant velocity feedback
    coord_mode: str = "lambda"   # "lambda" | "sigma" | "step"
    description: str = ""

    def total_blocks(self, depth: int = 40) -> int:
        return plan_blocks(self.plans, depth)

    def to_dict(self, depth: int = 40) -> dict[str, Any]:
        return {
            "name": self.name,
            "budget_tier": self.budget_tier,
            "steps": len(self.plans),
            "total_blocks": self.total_blocks(depth),
            "order": self.order,
            "video_coef": self.video_coef,
            "audio_coef": self.audio_coef,
            "max_ratio": self.max_ratio,
            "audio_mode": self.audio_mode,
            "storage": self.storage,
            "feedback": self.feedback,
            "coord_mode": self.coord_mode,
            "description": self.description,
            "plans": [
                {
                    "step": i,
                    "kind": p.kind,
                    "fn": p.fn,
                    "bn": p.bn,
                    "active_count": len(p.active) if p.active is not None else p.n_blocks(depth),
                    "gaps": p.gaps(depth),
                }
                for i, p in enumerate(self.plans)
            ],
        }


def _seg_active(depth: int, segs: Sequence[tuple[int, int]]) -> StepPlan:
    idx: list[int] = []
    for lo, hi in segs:
        idx.extend(range(lo, hi))
    return active(*idx)


def build_stage1_catalog(depth: int = 40, steps: int = 16) -> dict[str, CacheCandidate]:
    """Build controls (B, W, S8) + S1..S6 structural candidates at both S8 (<=352L) and W (<=440L) budgets.

    Note: ``Dp`` subgrids (e.g. 8/9/11 steps, no cache) are evaluated directly via ``denoise_subgrid`` with 0 cache.
    """
    assert depth == 40 and steps == 16, "Stage-1 catalog is sized for MAGI-2 40L x 16 steps"

    # Three staggered layer segments ([0,6)=6L, [6,28)=22L, [28,40)=12L)
    seg1 = (0, 6)
    seg2 = (6, 28)
    seg3 = (28, 40)

    def _make_plans(spec: dict[int, StepPlan]) -> tuple[StepPlan, ...]:
        return tuple(spec.get(i, full()) for i in range(steps))

    cat: dict[str, CacheCandidate] = {}

    # --- Controls ---
    cat["B"] = CacheCandidate(
        name="B",
        budget_tier="dense",
        plans=tuple(full() for _ in range(steps)),
        description="16-step full dense reference (640L)",
    )
    cat["W"] = CacheCandidate(
        name="W",
        budget_tier="w_440",
        plans=_make_plans({i: skip() for i in (8, 10, 11, 13, 14)}),
        order=0,
        description="Whole-step skip schedule (11 full + 5 whole-step skips = 440L)",
    )
    cat["S8"] = CacheCandidate(
        name="S8",
        budget_tier="s8_352",
        plans=_make_plans({i: partial(2, 2) for i in (5, 6, 8, 9, 10, 12, 13, 14)}),
        order=1,
        video_coef=0.65,
        feedback=0.7,
        coord_mode="step",
        description="S8 interval cache: skip {5,6,8,9,10,12,13,14} Fn2/Bn2, order=1 gain=0.65 feedback=0.7 (352L)",
    )

    # --- S8 Budget Tier (<= 352 layers, ~1.82x compute reduction) ---
    cat["S1_352"] = CacheCandidate(
        name="S1_352",
        budget_tier="s8_352",
        plans=_make_plans({i: partial(2, 6) for i in (4, 5, 7, 8, 9, 11, 12, 13, 14)}),
        description="Early-mid refresh {0..3, 6, 10, 15} (7 full) + 9 partial Fn2/Bn6 = 352L",
    )
    cat["S2_352"] = CacheCandidate(
        name="S2_352",
        budget_tier="s8_352",
        plans=_make_plans({i: partial(2, 6) for i in (4, 5, 6, 8, 9, 10, 12, 13, 14)}),
        description="Mid-late refresh {0..3, 7, 11, 15} (7 full, paired w/ S1) + 9 partial Fn2/Bn6 = 352L",
    )
    # S3_352: Full {0,1,2,15} (160L) + 12 staggered segment steps: 4*seg2(88) + 5*seg3(60) + 7*seg1(42) -> 350L
    s3_352_map: dict[int, StepPlan] = {
        3: _seg_active(depth, [seg1]),
        4: _seg_active(depth, [seg3]),
        5: _seg_active(depth, [seg2]),
        6: _seg_active(depth, [seg1, seg3]),
        7: _seg_active(depth, [seg2]),
        8: _seg_active(depth, [seg1]),
        9: _seg_active(depth, [seg3]),
        10: _seg_active(depth, [seg1, seg2]),
        11: _seg_active(depth, [seg3]),
        12: _seg_active(depth, [seg1]),
        13: _seg_active(depth, [seg1, seg2]),
        14: _seg_active(depth, [seg1, seg3]),
    }
    cat["S3_352"] = CacheCandidate(
        name="S3_352",
        budget_tier="s8_352",
        plans=_make_plans(s3_352_map),
        description="Staggered 3-segment rotation [0,6)/[6,28)/[28,40) w/ full {0,1,2,15} = 350L",
    )
    # S4_352: Concentrated heavy partial steps + whole-step skips
    s4_352_map: dict[int, StepPlan] = {
        3: skip(), 5: skip(), 7: skip(), 9: skip(), 11: skip(), 13: skip(),
        4: partial(4, 28), 6: partial(4, 28), 8: partial(4, 28),
        10: partial(4, 28), 12: partial(4, 28), 14: partial(4, 28),
    }
    cat["S4_352"] = CacheCandidate(
        name="S4_352",
        budget_tier="s8_352",
        plans=_make_plans(s4_352_map),
        description="Concentrated heavy partial {4,6,8,10,12,14} Fn4/Bn28 + 6 whole skips + full {0,1,2,15} = 352L",
    )
    # S5_352: Mid refresh + heavy late-stage partial steps (sigma drops fastest near end)
    s5_352_map: dict[int, StepPlan] = {
        4: skip(), 6: skip(), 8: skip(), 10: skip(), 11: skip(),
        5: partial(2, 15), 9: partial(2, 15),
        12: partial(2, 24), 13: partial(2, 24), 14: partial(2, 24),
    }
    cat["S5_352"] = CacheCandidate(
        name="S5_352",
        budget_tier="s8_352",
        plans=_make_plans(s5_352_map),
        description="Mid refresh {0..3,7,15} + heavy late partials {12,13,14} Fn2/Bn24 + mid {5,9} Fn2/Bn15 = 352L",
    )
    # S6_352: No-mid-refresh control
    cat["S6_352"] = CacheCandidate(
        name="S6_352",
        budget_tier="s8_352",
        plans=_make_plans({i: partial(2, 15) for i in range(2, 15)}),
        description="No-refresh control: full {0,1,15} + 13 partial Fn2/Bn15 = 341L",
    )

    # --- W Budget Tier (<= 440 layers, ~1.45x compute reduction) ---
    cat["S1_440"] = CacheCandidate(
        name="S1_440",
        budget_tier="w_440",
        plans=_make_plans({i: partial(2, 9) for i in (6, 7, 9, 10, 12, 13, 14)}),
        description="W-budget early-mid refresh {0..5, 8, 11, 15} (9 full) + 7 partial Fn2/Bn9 = 437L",
    )
    cat["S2_440"] = CacheCandidate(
        name="S2_440",
        budget_tier="w_440",
        plans=_make_plans({i: partial(2, 9) for i in (6, 7, 8, 10, 11, 13, 14)}),
        description="W-budget mid-late refresh {0..5, 9, 12, 15} (9 full, paired w/ S1) + 7 partial Fn2/Bn9 = 437L",
    )
    s3_440_map: dict[int, StepPlan] = {
        5: _seg_active(depth, [seg1, seg3]),
        6: _seg_active(depth, [seg2]),
        7: _seg_active(depth, [seg1, seg3]),
        8: _seg_active(depth, [seg2]),
        9: _seg_active(depth, [seg1, seg3]),
        10: _seg_active(depth, [seg2]),
        11: _seg_active(depth, [seg1, seg3]),
        12: _seg_active(depth, [seg2]),
        13: _seg_active(depth, [seg1, seg3]),
        14: _seg_active(depth, [seg2]),
    }
    cat["S3_440"] = CacheCandidate(
        name="S3_440",
        budget_tier="w_440",
        plans=_make_plans(s3_440_map),
        description="W-budget staggered 3-segment rotation w/ full {0..4, 15} = 440L",
    )
    s4_440_map: dict[int, StepPlan] = {
        5: skip(), 7: skip(), 9: skip(), 11: skip(), 13: skip(),
        6: partial(4, 28), 8: partial(4, 28), 10: partial(4, 28), 12: partial(4, 28), 14: partial(4, 28),
    }
    cat["S4_440"] = CacheCandidate(
        name="S4_440",
        budget_tier="w_440",
        plans=_make_plans(s4_440_map),
        description="W-budget concentrated heavy partial {6,8,10,12,14} Fn4/Bn28 + 5 skips + full {0..4,15} = 400L",
    )
    s5_440_map: dict[int, StepPlan] = {
        5: skip(), 7: skip(), 9: skip(), 11: skip(),
        6: partial(2, 18), 10: partial(2, 18),
        12: partial(2, 24), 13: partial(2, 24), 14: partial(2, 24),
    }
    cat["S5_440"] = CacheCandidate(
        name="S5_440",
        budget_tier="w_440",
        plans=_make_plans(s5_440_map),
        description="W-budget refresh {0..4, 8, 15} + heavy late partials {12..14} Fn2/Bn24 + {6,10} Fn2/Bn18 = 398L",
    )
    cat["S6_440"] = CacheCandidate(
        name="S6_440",
        budget_tier="w_440",
        plans=_make_plans({i: partial(2, 24) for i in range(3, 15)}),
        description="W-budget no-refresh control: full {0,1,2,15} + 12 partial Fn2/Bn24 = 472->436L",
    )
    # Keep S6_440 strictly <= 440L: 4 full (160) + 12 partial Fn2/Bn21 (23*12=276) = 436L
    cat["S6_440"] = CacheCandidate(
        name="S6_440",
        budget_tier="w_440",
        plans=_make_plans({i: partial(2, 21) for i in range(3, 15)}),
        description="W-budget no-refresh control: full {0,1,2,15} + 12 partial Fn2/Bn21 = 436L",
    )
    return cat


# ---------------------------------------------------------------------------
# Runtime Storage Converters (GPU BF16 / GPU FP32 / CPU Pinned)
# ---------------------------------------------------------------------------


def make_storage_hooks(storage: str):
    import torch

    if storage == "gpu_bf16":
        return (
            lambda t: t.detach().to(torch.bfloat16).contiguous(),
            lambda t, like: t.to(device=like.device, dtype=like.dtype),
        )
    if storage == "gpu_fp32":
        return (
            lambda t: t.detach().to(torch.float32).contiguous(),
            lambda t, like: t.to(device=like.device, dtype=like.dtype),
        )
    if storage == "cpu_pinned":
        def _store(t):
            # Use pageable CPU RAM (NOT pin_memory=True!) to avoid CachingHostAllocator power-of-2 bloat & RSS lock.
            cpu_t = torch.empty(t.shape, dtype=torch.bfloat16, device="cpu")
            cpu_t.copy_(t.detach().to(torch.bfloat16), non_blocking=False)
            return cpu_t

        def _load(t, like):
            return t.to(device=like.device, dtype=like.dtype, non_blocking=False)

        return _store, _load
    raise ValueError(f"Unknown residual storage mode: {storage!r}")


# ---------------------------------------------------------------------------
# MAGI-2 SM120 / PRO 6000 Context Manager (Layer-Interval Cache + Video KV)
# ---------------------------------------------------------------------------


@contextmanager
def install_pro6000_interval_cache(
    m: Any,
    model: Any,
    seq: Any,
    cand: CacheCandidate,
    *,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    stats_out: Optional[dict[str, Any]] = None,
):
    """Attach ``IntervalCacheEngine`` to a live MAGI-2 transformer for one T2V denoising trajectory.

    Hooks ``Magi2Transformer.forward`` (outer 40-layer loop) and ``attention_with_sinks`` (to capture per-rank Ulysses
    video KV ``[V, 1, 128]`` on active layers and concatenate cached video KV during compact A/T skipped layers).
    Zero interference when ``cand.name == "B"`` (all full steps).
    """
    import sys
    import torch
    import torch.distributed as dist

    depth = len(model.block.layers)
    steps = len(cand.plans)
    if cand.coord_mode == "lambda":
        v_coords = lambda_coords(steps, video_shift)
        a_coords = lambda_coords(steps, audio_shift)
    elif cand.coord_mode == "sigma":
        v_coords = shifted_sigmas(steps, video_shift)[:steps]
        a_coords = shifted_sigmas(steps, audio_shift)[:steps]
    else:
        v_coords = [float(i) for i in range(steps)]
        a_coords = [float(i) for i in range(steps)]

    ws = m.parallel.world_size()
    rk = m.parallel.rank()
    V = int(seq.V)
    total = int(seq.total)
    valid = int(seq.valid)
    n_at_total = total - V
    n_at_valid = valid - V
    assert V % ws == 0, f"seq.V={V} must be divisible by world_size={ws}"
    assert n_at_total < (total // ws), "Expected audio+text suffix to lie wholly on the final rank"
    active_total = ((n_at_valid + ws - 1) // ws) * ws
    active_local = active_total // ws
    last_rank = ws - 1

    # On 1-GPU long sequences (5s/10s 720p, V >= 80K), offload interval residuals to pinned Host RAM
    # automatically so 2-4x [V, 6144] BF16 residuals (5.5-11 GiB) never crowd 96 GiB VRAM!
    eff_storage = "cpu_pinned" if (ws == 1 and V >= 80_000 and cand.storage == "gpu_bf16") else cand.storage
    store_fn, load_fn = make_storage_hooks(eff_storage)
    v_engine = IntervalCacheEngine(
        depth,
        cand.plans,
        coords=v_coords,
        order=cand.order,
        coef=cand.video_coef,
        max_ratio=cand.max_ratio,
        store=store_fn,
        load=load_fn,
        strict=True,
    )
    a_engine = (
        IntervalCacheEngine(
            depth,
            cand.plans,
            coords=a_coords,
            order=cand.order,
            coef=cand.audio_coef,
            max_ratio=cand.max_ratio,
            store=store_fn,
            load=load_fn,
            strict=True,
        )
        if cand.audio_mode == "shared_residual"
        else None
    )

    has_whole_skip = any(pl.kind == "skip" for pl in cand.plans)

    # Determine which layers are EVER skipped in any future step (and their last-needed step index)
    last_skip_step_for_layer: dict[int, int] = {}
    for s_i, pl in enumerate(cand.plans):
        for lo, hi in pl.gaps(depth):
            for l_idx in range(lo, hi):
                last_skip_step_for_layer[l_idx] = s_i

    # Runtime state shared between Magi2Transformer.forward and attention hooks
    state: dict[str, Any] = {
        "layer_idx": 0,
        "step_idx": 0,
        "v_engine": v_engine,
        "a_engine": a_engine,
        "compact_at_mode": False,
        "capture_kv": False,
        "kv_cache": {},  # layer_idx -> (k_vid [V, g_loc, D] pinned bf16, v_vid [V, g_loc, D] pinned bf16)
        "at_rope_sharded": None,
        "at_ctx": None,
        "peak_kv_bytes": 0,
        "executed_video_blocks": 0,
        "executed_at_blocks": 0,
        "secant_before": None,
        "secant_pending": [],
    }
    v_ts = shifted_sigmas(steps, video_shift)

    # Locate active SM120 bf16 / attention hooks
    bf16_mods = []
    for mname in ("inference.backends.pro6000.sm120_bf16",):
        bm = sys.modules.get(mname)
        if bm is not None and bm not in bf16_mods:
            bf16_mods.append(bm)
    w2_mod = sys.modules.get("inference.backends.pro6000.sm120_attn_mhc")

    orig_tf_fwd = m.Magi2Transformer.forward
    orig_m_sinks = m.attention_with_sinks
    orig_bf16_sinks = [(bm, getattr(bm, "fast_attention_with_sinks", None)) for bm in bf16_mods]
    orig_w2_raw = getattr(w2_mod, "w2_run_raw_attn_lse", None) if w2_mod is not None else None
    dense_w2_raw = (
        getattr(w2_mod, "_SPARSE_ORIG_W2_RAW_LSE", orig_w2_raw)
        if w2_mod is not None
        else None
    )

    # Stream-ordered pageable Host RAM FP8-KV offload + single-slot reusable GPU staging buffer!
    # Eliminates BOTH:
    #   (1) cross-stream CUDA data race (main_stream allocator reuse vs kv_copy_stream FP8 read -> 0x7F/0xFF NaN!)
    #   (2) CachingHostAllocator power-of-2 pinned-RAM balloon (+41.8 GiB RSS lock on 5s 720p!)
    # On PCIe Gen5, 36 layers x 220 MiB FP8 KV takes only ~0.16s total per step on main_stream.
    dev_cuda = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_async_kv = False
    use_fp8_kv = bool(dev_cuda.type == "cuda" and ws == 1 and V >= 80_000 and hasattr(torch, "float8_e4m3fn"))
    offload_hv_obs = bool(dev_cuda.type == "cuda" and ws == 1 and V >= 80_000)
    kv_copy_stream: Optional[torch.cuda.Stream] = None
    d2h_events: dict[int, torch.cuda.Event] = {}
    h2d_ready_events: list[Optional[torch.cuda.Event]] = [None, None]
    gpu_slot_free_events: list[Optional[torch.cuda.Event]] = [None, None]
    gpu_kv_ring: list[Optional[tuple[torch.Tensor, torch.Tensor]]] = [None, None]
    gpu_fp8_stage: list[Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = [None, None]
    gpu_ring_layer: list[int] = [-1, -1]
    # Reusable pageable CPU buffer pool for interval obs/residual (max 3x [n_vid, 24576] BF16 = 15.4 GiB, ZERO 4th buf!)
    obs_free_pool: list[torch.Tensor] = []

    def _alloc_or_pop_cpu_buf(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        for idx_p in range(len(obs_free_pool) - 1, -1, -1):
            b = obs_free_pool[idx_p]
            if b.shape == shape and b.dtype == dtype:
                return obs_free_pool.pop(idx_p)
        return torch.empty(shape, dtype=dtype, device="cpu")

    def _quant_kv_fp8_gpu(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tf = t.float()
        sc = (tf.abs().amax(dim=-1) * (1.0 / 448.0)).clamp_min(1e-12)
        q_u8 = (tf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        return q_u8, sc.contiguous()

    def _capture_video_kv_async(li_c: int, k_src: torch.Tensor, v_src: torch.Tensor) -> None:
        """Stream-ordered copy of `[V, g_loc, D]` video KV into reusable Pageable Host RAM (FP8 E4M3 + FP32 scale)."""
        if not state["capture_kv"] or li_c not in last_skip_step_for_layer:
            return
        if state["step_idx"] >= last_skip_step_for_layer[li_c]:
            return
        k_v = k_src[:V].detach()
        v_v = v_src[:V].detach()
        if use_fp8_kv and k_v.is_cuda:
            kq_g, ksc_g = _quant_kv_fp8_gpu(k_v)
            vq_g, vsc_g = _quant_kv_fp8_gpu(v_v)
            if li_c not in state["kv_cache"]:
                state["kv_cache"][li_c] = (
                    torch.empty(kq_g.shape, dtype=torch.uint8, device="cpu"),
                    torch.empty(ksc_g.shape, dtype=torch.float32, device="cpu"),
                    torch.empty(vq_g.shape, dtype=torch.uint8, device="cpu"),
                    torch.empty(vsc_g.shape, dtype=torch.float32, device="cpu"),
                )
                cur_bytes = sum(
                    sum(t_i.numel() * t_i.element_size() for t_i in entry)
                    for entry in state["kv_cache"].values()
                )
                if cur_bytes > state["peak_kv_bytes"]:
                    state["peak_kv_bytes"] = cur_bytes
            kq_c, ksc_c, vq_c, vsc_c = state["kv_cache"][li_c]
            kq_c.copy_(kq_g, non_blocking=False)
            ksc_c.copy_(ksc_g, non_blocking=False)
            vq_c.copy_(vq_g, non_blocking=False)
            vsc_c.copy_(vsc_g, non_blocking=False)
            del kq_g, ksc_g, vq_g, vsc_g
            return

        if li_c not in state["kv_cache"]:
            state["kv_cache"][li_c] = (
                torch.empty(k_v.shape, dtype=k_v.dtype, device="cpu"),
                torch.empty(v_v.shape, dtype=v_v.dtype, device="cpu"),
            )
            cur_bytes = sum(
                sum(t_i.numel() * t_i.element_size() for t_i in entry)
                for entry in state["kv_cache"].values()
            )
            if cur_bytes > state["peak_kv_bytes"]:
                state["peak_kv_bytes"] = cur_bytes
        kc, vc = state["kv_cache"][li_c]
        kc.copy_(k_v, non_blocking=False)
        vc.copy_(v_v, non_blocking=False)

    def _enqueue_kv_prefetch(li_p: int, device_t: torch.device) -> None:
        """Async H2D prefetch cached video KV for layer `li_p` into 2-slot GPU ring (`slot = li_p % 2`)."""
        if not use_async_kv or kv_copy_stream is None or li_p not in state["kv_cache"]:
            return
        entry = state["kv_cache"][li_p]
        slot = li_p % 2
        if len(entry) == 4:
            kq_c, ksc_c, vq_c, vsc_c = entry
            g_loc, d_dim = int(kq_c.shape[1]), int(kq_c.shape[2])
            if gpu_kv_ring[slot] is None or gpu_kv_ring[slot][0].shape != (1, V + n_at_valid, g_loc, d_dim):
                gpu_kv_ring[slot] = (
                    torch.empty((1, V + n_at_valid, g_loc, d_dim), dtype=torch.bfloat16, device=device_t),
                    torch.empty((1, V + n_at_valid, g_loc, d_dim), dtype=torch.bfloat16, device=device_t),
                )
            if gpu_fp8_stage[slot] is None or gpu_fp8_stage[slot][0].shape != kq_c.shape:
                gpu_fp8_stage[slot] = (
                    torch.empty(kq_c.shape, dtype=torch.uint8, device=device_t),
                    torch.empty(ksc_c.shape, dtype=torch.bfloat16, device=device_t),
                    torch.empty(vq_c.shape, dtype=torch.uint8, device=device_t),
                    torch.empty(vsc_c.shape, dtype=torch.bfloat16, device=device_t),
                )
            gk, gv = gpu_kv_ring[slot]
            kq_g, ksc_g, vq_g, vsc_g = gpu_fp8_stage[slot]
            with torch.cuda.stream(kv_copy_stream):
                ev_free = gpu_slot_free_events[slot]
                if ev_free is not None:
                    kv_copy_stream.wait_event(ev_free)
                ev_d2h = d2h_events.get(li_p)
                if ev_d2h is not None:
                    kv_copy_stream.wait_event(ev_d2h)
                kq_g.copy_(kq_c, non_blocking=True)
                ksc_g.copy_(ksc_c, non_blocking=True)
                vq_g.copy_(vq_c, non_blocking=True)
                vsc_g.copy_(vsc_c, non_blocking=True)
                gk[0, :V].copy_(kq_g.view(torch.float8_e4m3fn).to(torch.bfloat16) * ksc_g.unsqueeze(-1))
                gv[0, :V].copy_(vq_g.view(torch.float8_e4m3fn).to(torch.bfloat16) * vsc_g.unsqueeze(-1))
                ev_h2d = torch.cuda.Event()
                ev_h2d.record(kv_copy_stream)
                h2d_ready_events[slot] = ev_h2d
                gpu_ring_layer[slot] = li_p
            return

        kc, vc = entry
        g_loc, d_dim = int(kc.shape[1]), int(kc.shape[2])
        if gpu_kv_ring[slot] is None or gpu_kv_ring[slot][0].shape != (1, V + n_at_valid, g_loc, d_dim):
            gpu_kv_ring[slot] = (
                torch.empty((1, V + n_at_valid, g_loc, d_dim), dtype=kc.dtype, device=device_t),
                torch.empty((1, V + n_at_valid, g_loc, d_dim), dtype=vc.dtype, device=device_t),
            )
        gk, gv = gpu_kv_ring[slot]
        with torch.cuda.stream(kv_copy_stream):
            ev_free = gpu_slot_free_events[slot]
            if ev_free is not None:
                kv_copy_stream.wait_event(ev_free)
            ev_d2h = d2h_events.get(li_p)
            if ev_d2h is not None:
                kv_copy_stream.wait_event(ev_d2h)
            gk[0, :V].copy_(kc, non_blocking=True)
            gv[0, :V].copy_(vc, non_blocking=True)
            ev_h2d = torch.cuda.Event()
            ev_h2d.record(kv_copy_stream)
            h2d_ready_events[slot] = ev_h2d
            gpu_ring_layer[slot] = li_p

    def _load_kv_entry_to_gpu(li_l: int, device_t: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        entry = state["kv_cache"][li_l]
        if len(entry) == 4:
            kq_c, ksc_c, vq_c, vsc_c = entry
            if gpu_fp8_stage[0] is None or gpu_fp8_stage[0][0].shape != kq_c.shape:
                gpu_fp8_stage[0] = (
                    torch.empty(kq_c.shape, dtype=torch.uint8, device=device_t),
                    torch.empty(ksc_c.shape, dtype=ksc_c.dtype, device=device_t),
                    torch.empty(vq_c.shape, dtype=torch.uint8, device=device_t),
                    torch.empty(vsc_c.shape, dtype=vsc_c.dtype, device=device_t),
                )
            kq_g, ksc_g, vq_g, vsc_g = gpu_fp8_stage[0]
            kq_g.copy_(kq_c, non_blocking=False)
            ksc_g.copy_(ksc_c, non_blocking=False)
            vq_g.copy_(vq_c, non_blocking=False)
            vsc_g.copy_(vsc_c, non_blocking=False)
            k_vid = (kq_g.view(torch.float8_e4m3fn).float() * ksc_g.float().unsqueeze(-1)).to(torch.bfloat16)
            v_vid = (vq_g.view(torch.float8_e4m3fn).float() * vsc_g.float().unsqueeze(-1)).to(torch.bfloat16)
            return k_vid, v_vid
        kc, vc = entry
        return kc.to(device_t, non_blocking=False), vc.to(device_t, non_blocking=False)

    def _predict_add_vid_inplace(h_full: torch.Tensor, nv_rows: int, key: Any) -> None:
        """In-place `h_full[:nv_rows] += v_engine._predict(key, ...)` chunked at 16K rows (ZERO 5-10 GiB VRAM spike!)."""
        if not offload_hv_obs:
            h_full[:nv_rows].add_(v_engine._predict(key, h_full[:nv_rows]))
            return
        hist_entry = v_engine.hist.get(key)
        if hist_entry is None or not hist_entry.items:
            raise KeyError(key)
        t_now = v_engine.coords[v_engine.step]
        c1, r1_cpu = hist_entry.items[-1]
        use_o1 = (v_engine.order == 1 and len(hist_entry.items) >= 2 and v_engine.coef != 0.0)
        if use_o1:
            c0, r0_cpu = hist_entry.items[0]
            if c1 == c0:
                use_o1 = False
            else:
                ratio = max(-v_engine.max_ratio, min(v_engine.max_ratio, (t_now - c1) / (c1 - c0)))
                alpha = float(v_engine.coef * ratio)
        for r0_i in range(0, nv_rows, 16384):
            r1_i = min(nv_rows, r0_i + 16384)
            r1_g = r1_cpu[r0_i:r1_i].to(device=h_full.device, dtype=h_full.dtype, non_blocking=False)
            if use_o1:
                r0_g = r0_cpu[r0_i:r1_i].to(device=h_full.device, dtype=h_full.dtype, non_blocking=False)
                r1_g.add_(r1_g - r0_g, alpha=alpha)
                del r0_g
            h_full[r0_i:r1_i].add_(r1_g)
            del r1_g

    def _release_gpu_kv_ring() -> None:
        if use_async_kv and kv_copy_stream is not None:
            torch.cuda.current_stream(dev_cuda).wait_stream(kv_copy_stream)
        gpu_kv_ring[0] = None
        gpu_kv_ring[1] = None
        gpu_fp8_stage[0] = None
        gpu_fp8_stage[1] = None
        gpu_ring_layer[0] = -1
        gpu_ring_layer[1] = -1
        h2d_ready_events[0] = None
        h2d_ready_events[1] = None
        gpu_slot_free_events[0] = None
        gpu_slot_free_events[1] = None

    def _run_sinks_asym(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, q_valid: int) -> torch.Tensor:
        """FlashAttention with sinks supporting asymmetric ``S_q != S_kv`` (compact A/T queries over full V+A/T KV)."""
        s_q, h_loc, d_dim = q.shape
        if q_valid <= 0:
            return torch.zeros_like(q)
        qv = q[None, :q_valid].contiguous()
        kv = k[None].contiguous()
        vv = v[None].contiguous()
        if w2_mod is not None and dense_w2_raw is not None:
            try:
                backend = w2_mod.w2_select_attn_backend(
                    q.device, bf16_mods[0] if bf16_mods else None, h_q=int(h_loc), g_kv=int(k.shape[1])
                )
            except TypeError:
                backend = w2_mod.w2_select_attn_backend(q.device, bf16_mods[0] if bf16_mods else None)
            mult = float(getattr(w2_mod, "_SM120_LSE_MULT", getattr(w2_mod, "_W2_LSE_MULT", 1.0)))
            out, lse = dense_w2_raw(qv, kv, vv, backend)
        else:
            from flash_attn import flash_attn_func
            out, lse, _ = flash_attn_func(qv, kv, vv, softmax_scale=d_dim**-0.5, return_attn_probs=True)
            mult = 1.0
        w = torch.sigmoid(lse.reshape(h_loc, q_valid).float().T * mult - sinks.float())
        z = (out[0].float() * w[..., None]).to(q.dtype)
        if q_valid < s_q:
            z = torch.cat((z, z.new_zeros(s_q - q_valid, h_loc, d_dim)), dim=0)
        return z

    # Optional hook into active SM120SparseEngine (only needed for multi-GPU `ws > 1` L4 ring_kv/allgather_kv;
    # on `ws == 1` with `w2_mod`, `_hooked_w2_raw_lse` handles async pinned capture with zero duplication!)
    sparse_eng = getattr(m, "_rba_sparse_engine", None)
    prev_sparse_cap = getattr(sparse_eng, "kv_capture_hook", None) if sparse_eng is not None else None

    def _sparse_kv_cap(li_sp: int, kv_st: int, k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> None:
        if ws == 1 and w2_mod is not None:
            return
        if not state["capture_kv"] or li_sp not in last_skip_step_for_layer:
            return
        if state["step_idx"] >= last_skip_step_for_layer[li_sp]:
            return
        if kv_st >= V:
            return
        take = min(int(k_chunk.shape[1]), V - kv_st)
        if take <= 0:
            return
        g_tot = int(k_chunk.shape[2])
        g_loc = max(1, g_tot // max(1, ws))
        h0, h1 = rk * g_loc, (rk + 1) * g_loc
        if li_sp not in state["kv_cache"]:
            state["kv_cache"][li_sp] = (
                torch.empty((V, g_loc, k_chunk.shape[-1]), dtype=k_chunk.dtype, device="cpu"),
                torch.empty((V, g_loc, v_chunk.shape[-1]), dtype=v_chunk.dtype, device="cpu"),
            )
        kc, vc = state["kv_cache"][li_sp]
        kc[kv_st : kv_st + take].copy_(k_chunk[0, :take, h0:h1].detach(), non_blocking=False)
        vc[kv_st : kv_st + take].copy_(v_chunk[0, :take, h0:h1].detach(), non_blocking=False)
        cur_bytes = sum((kt.numel() + vt.numel()) * kt.element_size() for kt, vt in state["kv_cache"].values())
        if cur_bytes > state["peak_kv_bytes"]:
            state["peak_kv_bytes"] = cur_bytes

    if sparse_eng is not None and cand.audio_mode == "full_kv":
        sparse_eng.kv_capture_hook = _sparse_kv_cap

    def _hooked_w2_raw_lse(qv: torch.Tensor, kv: torch.Tensor, vv: torch.Tensor, backend: str):
        li = state["layer_idx"]
        if state["compact_at_mode"]:
            slot = li % 2
            if use_async_kv and gpu_kv_ring[slot] is not None and gpu_ring_layer[slot] == li:
                cur_s = torch.cuda.current_stream(qv.device)
                ev_h2d = h2d_ready_events[slot]
                if ev_h2d is not None:
                    cur_s.wait_event(ev_h2d)
                k_full, v_full = gpu_kv_ring[slot]
                k_full[0, V : V + kv.shape[1]].copy_(kv[0])
                v_full[0, V : V + vv.shape[1]].copy_(vv[0])
                out, lse = dense_w2_raw(qv, k_full, v_full, backend)
                ev_free = torch.cuda.Event()
                ev_free.record(cur_s)
                gpu_slot_free_events[slot] = ev_free
                return out, lse
            k_vid_raw, v_vid_raw = _load_kv_entry_to_gpu(li, qv.device)
            k_full = torch.cat((k_vid_raw.unsqueeze(0), kv), dim=1)
            v_full = torch.cat((v_vid_raw.unsqueeze(0), vv), dim=1)
            del k_vid_raw, v_vid_raw
            return dense_w2_raw(qv, k_full, v_full, backend)
        if state["capture_kv"]:
            _capture_video_kv_async(li, kv[0], vv[0])
        return orig_w2_raw(qv, kv, vv, backend)

    def _hooked_sinks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid_arg: int, _up: Any = None) -> torch.Tensor:
        li = state["layer_idx"]
        if state["compact_at_mode"]:
            slot = li % 2
            if use_async_kv and gpu_kv_ring[slot] is not None and gpu_ring_layer[slot] == li:
                cur_s = torch.cuda.current_stream(q.device)
                ev_h2d = h2d_ready_events[slot]
                if ev_h2d is not None:
                    cur_s.wait_event(ev_h2d)
                k_full, v_full = gpu_kv_ring[slot]
                k_full[0, V : V + n_at_valid].copy_(k[:n_at_valid])
                v_full[0, V : V + n_at_valid].copy_(v[:n_at_valid])
                out_z = _run_sinks_asym(q, k_full[0], v_full[0], sinks, n_at_valid)
                ev_free = torch.cuda.Event()
                ev_free.record(cur_s)
                gpu_slot_free_events[slot] = ev_free
                return out_z
            k_vid, v_vid = _load_kv_entry_to_gpu(li, q.device)
            k_full = torch.cat((k_vid, k[:n_at_valid]), dim=0)
            v_full = torch.cat((v_vid, v[:n_at_valid]), dim=0)
            del k_vid, v_vid
            return _run_sinks_asym(q, k_full, v_full, sinks, n_at_valid)
        if state["capture_kv"] and w2_mod is None:
            _capture_video_kv_async(li, k, v)
        if _up is not None and orig_bf16_sinks:
            return orig_bf16_sinks[0][1](q, k, v, sinks, valid_arg, _up)
        return orig_m_sinks(q, k, v, sinks, valid_arg)

    def _share_at_from_last_rank(x_full_local: torch.Tensor, is_rope: bool = False) -> torch.Tensor:
        """Broadcast compact `[n_at_valid -> active_total]` suffix from final rank and slice this rank's share."""
        tail_shape = x_full_local.shape[1:]
        buf = x_full_local.new_zeros((active_total, *tail_shape))
        if rk == last_rank:
            src_slice = x_full_local[-n_at_total : -n_at_total + n_at_valid] if n_at_valid < n_at_total else x_full_local[-n_at_total:]
            buf[:n_at_valid].copy_(src_slice)
            if is_rope and active_total > n_at_valid:
                buf[n_at_valid:].copy_(src_slice[-1:].expand(active_total - n_at_valid, *tail_shape))
        if ws > 1:
            dist.broadcast(buf, src=last_rank)
        return buf[rk * active_local : (rk + 1) * active_local].contiguous()

    def _cached_transformer_forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid_arg: int,
    ) -> torch.Tensor:
        si = state["step_idx"]
        plan = cand.plans[si]
        if sparse_eng is not None:
            sparse_eng.set_step(si)
            sparse_eng._tls.in_fwd = True
            sparse_eng._tls.step_idx = si
            sparse_eng._tls.layer_cursor = 0
            sparse_eng._tls.modality_global = modality
            sparse_eng._tls.valid = int(valid_arg)
            sparse_eng._tls.total_rows = int(x.shape[0])
            w6_l4_e = getattr(sparse_eng, "_w6_l4_engine", None)
            if w6_l4_e is not None:
                w6_l4_e.set_step(si)
        if plan.kind == "full" and cand.audio_mode == "shared_residual" and not last_skip_step_for_layer:
            # Pure dense control path
            state["executed_video_blocks"] += depth
            state["executed_at_blocks"] += depth
            state["step_idx"] = si + 1
            return orig_tf_fwd(self, x, text, coords, modality, time_features, valid_arg)

        # Build PreAdapter hidden matching sm120_bf16
        start, end = m.parallel.row_range(x.shape[0])
        rows = end - start
        is_text = modality == m.TEXT
        t_start = int(is_text[:start].sum())
        t_end = int(is_text[:end].sum())
        text_local = text[t_start:t_end]
        coords_local = coords[start:end]
        modality_local = modality[start:end]
        ctx = m.ForwardContext(modality_local, valid_arg)
        rope = self.pre_adapter.rope(coords_local).contiguous()

        x_sorted = x[start:end][ctx.perm]
        tf_sorted = time_features[start:end][ctx.perm]
        n_vid, n_aud, n_txt = ctx.sizes[m.VIDEO], ctx.sizes[m.AUDIO], ctx.sizes[m.TEXT]

        pre = self.pre_adapter
        hidden = torch.empty((rows, pre.width), dtype=torch.bfloat16, device=x.device)
        if n_vid > 0:
            v_in = pre.video_embedder.in_features
            for r0 in range(0, n_vid, 4096):
                r1 = min(n_vid, r0 + 4096)
                hidden[r0:r1] = pre.video_embedder(x_sorted[r0:r1, :v_in].float()).to(torch.bfloat16)
        if n_aud > 0:
            a_in = pre.audio_embedder.in_features
            hidden[n_vid : n_vid + n_aud] = pre.audio_embedder(x_sorted[n_vid : n_vid + n_aud, :a_in].float()).to(torch.bfloat16)
        if n_txt > 0:
            hidden[n_vid + n_aud :] = pre.text_embedder(text_local.float()).to(torch.bfloat16)
        elif n_vid + n_aud < rows:
            hidden[n_vid + n_aud :].zero_()
        hidden[:, : tf_sorted.shape[-1]] = tf_sorted.to(torch.bfloat16)
        del x_sorted, tf_sorted

        if state["at_rope_sharded"] is None and cand.audio_mode == "full_kv":
            state["at_rope_sharded"] = _share_at_from_last_rank(rope, is_rope=True)
            at_mods_full = torch.full((active_total,), m.TEXT, dtype=modality.dtype, device=x.device)
            at_mods_full[:n_at_valid] = seq.modality[V:valid]
            at_mods_loc = at_mods_full[rk * active_local : (rk + 1) * active_local]
            state["at_ctx"] = m.ForwardContext(at_mods_loc, n_at_valid)

        layers = self.block.layers

        if cand.audio_mode == "shared_residual":
            # Both video and audio follow IntervalCacheEngine (with separate coords & coefs for video vs audio)
            def _make_block_fn(li_idx: int) -> Callable[[torch.Tensor], torch.Tensor]:
                def _fn(h_in: torch.Tensor) -> torch.Tensor:
                    state["layer_idx"] = li_idx
                    state["compact_at_mode"] = False
                    state["capture_kv"] = False
                    state["executed_video_blocks"] += 1
                    state["executed_at_blocks"] += 1
                    return layers[li_idx](h_in, rope, ctx)
                return _fn

            if n_aud == 0 and n_txt == 0:
                hidden = v_engine.run(hidden, [_make_block_fn(j) for j in range(depth)])
                # Keep a_engine step counter synchronized on video-only ranks
                a_engine.step += 1
            else:
                # Rank 7 holds both video [0:n_vid] and audio/text [n_vid:]; combine predictions cleanly!
                # On full/active blocks, run full layer; on skipped gaps, video uses v_engine and audio uses a_engine.
                if plan.kind == "skip":
                    v_out = hidden[:n_vid] + v_engine._predict(("whole",), hidden[:n_vid])
                    a_out = hidden[n_vid:] + a_engine._predict(("whole",), hidden[n_vid:])
                    hidden = torch.cat((v_out, a_out), dim=0)
                    v_engine.block_calls.append(0)
                    a_engine.block_calls.append(0)
                    v_engine.step += 1
                    a_engine.step += 1
                else:
                    h_vid_in, h_at_in = hidden[:n_vid], hidden[n_vid:]
                    gaps = plan.gaps(depth)
                    gap_at = {lo: hi for lo, hi in gaps}
                    needed_lo = {lo_i for lo_i, _ in v_engine.intervals}
                    max_hi_for_lo = {lo_i: max(hi_i for l2, hi_i in v_engine.intervals if l2 == lo_i) for lo_i in needed_lo}
                    hv_obs: dict[int, torch.Tensor] = {}
                    ha_obs: dict[int, torch.Tensor] = {}
                    k = 0
                    calls = 0
                    while k < depth:
                        if k in gap_at:
                            hi = gap_at[k]
                            key = (k, hi)
                            v_new = hidden[:n_vid] + v_engine._predict(key, hidden[:n_vid])
                            a_new = hidden[n_vid:] + a_engine._predict(key, hidden[n_vid:])
                            hidden = torch.cat((v_new, a_new), dim=0)
                            hv_obs.clear()
                            ha_obs.clear()
                            k = hi
                            continue
                        if k in needed_lo:
                            hv_obs[k] = hidden[:n_vid]
                            ha_obs[k] = hidden[n_vid:]
                        hidden = _make_block_fn(k)(hidden)
                        calls += 1
                        k += 1
                        cur_hv = hidden[:n_vid]
                        cur_ha = hidden[n_vid:]
                        for lo_i, hi_i in v_engine.intervals:
                            if hi_i == k and lo_i in hv_obs:
                                if plan.kind == "full" or (lo_i, hi_i) not in gap_at.items():
                                    v_engine._save((lo_i, hi_i), cur_hv - hv_obs[lo_i])
                                    a_engine._save((lo_i, hi_i), cur_ha - ha_obs[lo_i])
                        for lo_done in [lo_i for lo_i in list(hv_obs.keys()) if max_hi_for_lo.get(lo_i, -1) <= k]:
                            del hv_obs[lo_done]
                            ha_obs.pop(lo_done, None)
                    hv_obs.clear()
                    ha_obs.clear()
                    v_engine._save(("whole",), hidden[:n_vid] - h_vid_in)
                    a_engine._save(("whole",), hidden[n_vid:] - h_at_in)
                    v_engine.block_calls.append(calls)
                    a_engine.block_calls.append(calls)
                    v_engine.step += 1
                    a_engine.step += 1
        else:
            # Default ``full_kv`` mode: video follows IntervalCacheEngine, audio/text ALWAYS runs every layer!
            # Only retain `h_vid_in` when a whole-step skip plan exists (avoids pinning 5.36-10.5 GiB GPU tensor!).
            h_vid_in: Optional[torch.Tensor] = None
            if has_whole_skip:
                if offload_hv_obs:
                    h_vid_in = _alloc_or_pop_cpu_buf(tuple(hidden[:n_vid].shape), torch.bfloat16)
                    h_vid_in.copy_(hidden[:n_vid].detach(), non_blocking=False)
                else:
                    h_vid_in = hidden[:n_vid]
            if plan.kind == "skip":
                # Run compact A/T across all 40 layers with async H2D prefetched video KV!
                at_loc = _share_at_from_last_rank(hidden, is_rope=False)
                _predict_add_vid_inplace(hidden, n_vid, ("whole",))
                state["compact_at_mode"] = True
                m._rba_cache_compact_at = True
                state["capture_kv"] = False
                try:
                    _enqueue_kv_prefetch(0, x.device)
                    for j in range(depth):
                        if j + 1 < depth:
                            _enqueue_kv_prefetch(j + 1, x.device)
                        state["layer_idx"] = j
                        at_loc = layers[j](at_loc, state["at_rope_sharded"], state["at_ctx"])
                        state["executed_at_blocks"] += 1
                finally:
                    state["compact_at_mode"] = False
                    m._rba_cache_compact_at = False
                    _release_gpu_kv_ring()
                at_full = at_loc if ws == 1 else m.parallel.gather_rows(at_loc)
                if rk == last_rank:
                    hidden[n_vid : n_vid + n_at_valid].copy_(at_full[:n_at_valid])
                del at_loc, at_full
                v_engine.block_calls.append(0)
                v_engine.reads.append([("whole",)])
                v_engine.step += 1
            else:
                gaps = plan.gaps(depth)
                gap_at = {lo: hi for lo, hi in gaps}
                needed_lo = {lo_i for lo_i, _ in v_engine.intervals}
                max_hi_for_lo = {lo_i: max(hi_i for l2, hi_i in v_engine.intervals if l2 == lo_i) for lo_i in needed_lo}
                hv_obs: dict[int, torch.Tensor] = {}
                k = 0
                calls = 0
                reads = []
                while k < depth:
                    if k in gap_at:
                        hi = gap_at[k]
                        key = (k, hi)
                        reads.append(key)
                        # Extract compact A/T BEFORE in-place video residual update, then run [k..hi-1]!
                        at_loc = _share_at_from_last_rank(hidden, is_rope=False)
                        _predict_add_vid_inplace(hidden, n_vid, key)
                        state["compact_at_mode"] = True
                        m._rba_cache_compact_at = True
                        state["capture_kv"] = False
                        try:
                            _enqueue_kv_prefetch(k, x.device)
                            for j in range(k, hi):
                                if j + 1 < hi:
                                    _enqueue_kv_prefetch(j + 1, x.device)
                                state["layer_idx"] = j
                                at_loc = layers[j](at_loc, state["at_rope_sharded"], state["at_ctx"])
                                state["executed_at_blocks"] += 1
                        finally:
                            state["compact_at_mode"] = False
                            m._rba_cache_compact_at = False
                            _release_gpu_kv_ring()
                        at_full = at_loc if ws == 1 else m.parallel.gather_rows(at_loc)
                        if rk == last_rank:
                            hidden[n_vid : n_vid + n_at_valid].copy_(at_full[:n_at_valid])
                        del at_loc, at_full
                        hv_obs.clear()
                        k = hi
                        continue
                    if k in needed_lo:
                        if offload_hv_obs:
                            obs_cpu = _alloc_or_pop_cpu_buf(tuple(hidden[:n_vid].shape), torch.bfloat16)
                            obs_cpu.copy_(hidden[:n_vid].detach(), non_blocking=False)
                            hv_obs[k] = obs_cpu
                        else:
                            hv_obs[k] = hidden[:n_vid]
                    state["layer_idx"] = k
                    state["compact_at_mode"] = False
                    state["capture_kv"] = True
                    if sparse_eng is not None:
                        sparse_eng._tls.layer_cursor = k
                    hidden = layers[k](hidden, rope, ctx)
                    calls += 1
                    state["executed_video_blocks"] += 1
                    state["executed_at_blocks"] += 1
                    k += 1
                    for lo_i, hi_i in v_engine.intervals:
                        if hi_i == k and lo_i in hv_obs:
                            if plan.kind == "full" or (lo_i, hi_i) not in gap_at.items():
                                cur_hv = hidden[:n_vid]
                                if offload_hv_obs and not hv_obs[lo_i].is_cuda:
                                    # Compute residual IN-PLACE into `obs_ref` when this is the last interval using `lo_i`!
                                    # Caps Host RAM to 3 reusable pageable buffers (15.4 GiB) with ZERO 4th buffer & ZERO pinned lock!
                                    can_reuse_obs = (max_hi_for_lo.get(lo_i, -1) <= k)
                                    obs_ref = hv_obs.pop(lo_i) if can_reuse_obs else hv_obs[lo_i]
                                    res_cpu = obs_ref if can_reuse_obs else _alloc_or_pop_cpu_buf(tuple(cur_hv.shape), torch.bfloat16)
                                    for r0_c in range(0, n_vid, 16384):
                                        r1_c = min(n_vid, r0_c + 16384)
                                        diff_c = cur_hv[r0_c:r1_c] - obs_ref[r0_c:r1_c].to(cur_hv.device, non_blocking=False)
                                        res_cpu[r0_c:r1_c].copy_(diff_c, non_blocking=False)
                                        del diff_c
                                    h_slot = v_engine.hist.setdefault((lo_i, hi_i), _Hist())
                                    if len(h_slot.items) >= 2:
                                        _, evicted = h_slot.items.pop(0)
                                        if not evicted.is_cuda:
                                            obs_free_pool.append(evicted)
                                    h_slot.items.append((v_engine.coords[v_engine.step], res_cpu))
                                else:
                                    v_engine._save((lo_i, hi_i), cur_hv - hv_obs[lo_i])
                                del cur_hv
                    for lo_done in [lo_i for lo_i in list(hv_obs.keys()) if max_hi_for_lo.get(lo_i, -1) <= k]:
                        rem_b = hv_obs.pop(lo_done)
                        if offload_hv_obs and not rem_b.is_cuda:
                            obs_free_pool.append(rem_b)
                for rem_b in hv_obs.values():
                    if offload_hv_obs and not rem_b.is_cuda:
                        obs_free_pool.append(rem_b)
                hv_obs.clear()
                if has_whole_skip and h_vid_in is not None:
                    if offload_hv_obs and not h_vid_in.is_cuda:
                        for r0_c in range(0, n_vid, 16384):
                            r1_c = min(n_vid, r0_c + 16384)
                            diff_c = hidden[r0_c:r1_c] - h_vid_in[r0_c:r1_c].to(hidden.device, non_blocking=False)
                            h_vid_in[r0_c:r1_c].copy_(diff_c, non_blocking=False)
                            del diff_c
                        h_w = v_engine.hist.setdefault(("whole",), _Hist())
                        if len(h_w.items) >= 2:
                            _, evicted_w = h_w.items.pop(0)
                            if not evicted_w.is_cuda:
                                obs_free_pool.append(evicted_w)
                        h_w.items.append((v_engine.coords[v_engine.step], h_vid_in))
                    else:
                        v_engine._save(("whole",), hidden[:n_vid] - h_vid_in)
                del h_vid_in
                v_engine.block_calls.append(calls)
                v_engine.reads.append(reads)
                v_engine.step += 1

        # Free any cached layer KV that is no longer needed by any remaining step
        for l_del in [li_k for li_k in list(state["kv_cache"].keys()) if last_skip_step_for_layer.get(li_k, -1) <= si]:
            ev_d = d2h_events.pop(l_del, None)
            if ev_d is not None and use_async_kv:
                ev_d.synchronize()
            del state["kv_cache"][l_del]

        # PostAdapter
        post = self.post_adapter
        out_sorted = torch.zeros((rows, post.out_dim), dtype=torch.float32, device=x.device)
        if n_vid > 0:
            lin_v = post.final_linear_video
            for r0 in range(0, n_vid, 4096):
                r1 = min(n_vid, r0 + 4096)
                out_sorted[r0:r1, : lin_v.out_features] = torch.nn.functional.linear(
                    m.rms_norm(hidden[r0:r1], None, [], 1e-6, torch.float32), lin_v.weight.float()
                )
        if n_aud > 0:
            lin_a = post.final_linear_audio
            out_sorted[n_vid : n_vid + n_aud, : lin_a.out_features] = torch.nn.functional.linear(
                m.rms_norm(hidden[n_vid : n_vid + n_aud], None, [], 1e-6, torch.float32), lin_a.weight.float()
            )
        del hidden
        out_full = m.parallel.gather_rows(out_sorted[ctx.inv_perm])

        # Optional Euler secant video velocity error feedback
        if cand.feedback > 0.0:
            v_vel = out_full[:V]
            if plan.kind != "full":
                state["secant_pending"].append((si, v_vel.detach().clone()))
            else:
                if state["secant_pending"] and state["secant_before"] is not None:
                    left_i, anchor_v = state["secant_before"]
                    corr = torch.zeros_like(v_vel)
                    for j_s, guess_v in state["secant_pending"]:
                        frac = (v_ts[left_i] - v_ts[j_s]) / max(v_ts[left_i] - v_ts[si], 1e-12)
                        delta = torch.lerp(anchor_v, v_vel, frac) - guess_v
                        corr.add_(delta, alpha=(v_ts[j_s] - v_ts[j_s + 1]) / max(v_ts[si] - v_ts[si + 1], 1e-12))
                    out_full = torch.cat((v_vel.add(corr, alpha=cand.feedback), out_full[V:]), dim=0)
                    state["secant_pending"].clear()
                if si + 1 < steps and cand.plans[si + 1].kind != "full":
                    state["secant_before"] = (si, v_vel.detach().clone())
                else:
                    state["secant_before"] = None

        state["step_idx"] = si + 1
        return out_full

    def _cached_tf_entry(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        # Propagate `sm120_comm_graph._TLS.in_transformer_fwd = True` so W3's zero-alloc in-place
        # `mhc_post_mix_inplace_sm120` stays active inside S8 (saves 5.35 GiB on 5s / 10.47 GiB on 10s!).
        _cg_mod = sys.modules.get("inference.backends.pro6000.sm120_comm_graph")
        _cg_tls = getattr(_cg_mod, "_TLS", None) if _cg_mod is not None else None
        _prev_in_tf = getattr(_cg_tls, "in_transformer_fwd", False) if _cg_tls is not None else False
        if _cg_tls is not None:
            _cg_tls.in_transformer_fwd = True
        try:
            return _cached_transformer_forward(self, *args, **kwargs)
        finally:
            if _cg_tls is not None:
                _cg_tls.in_transformer_fwd = _prev_in_tf

    m.Magi2Transformer.forward = _cached_tf_entry
    m.attention_with_sinks = lambda q, k, v, sinks, val: _hooked_sinks(q, k, v, sinks, val, None)
    for bm, orig_bs in orig_bf16_sinks:
        if orig_bs is not None:
            bm.fast_attention_with_sinks = _hooked_sinks
    if w2_mod is not None and orig_w2_raw is not None:
        w2_mod.w2_run_raw_attn_lse = _hooked_w2_raw_lse

    try:
        yield state
        assert v_engine.done(), f"Incomplete trajectory: ran {v_engine.step}/{steps} steps"
        if stats_out is not None:
            stats_out.update(
                {
                    "candidate": cand.name,
                    "expected_video_blocks": cand.total_blocks(depth),
                    "executed_video_blocks": state["executed_video_blocks"],
                    "executed_at_blocks": state["executed_at_blocks"],
                    "block_calls_per_step": list(v_engine.block_calls),
                    "peak_kv_cache_gib": round(state["peak_kv_bytes"] / (1024**3), 4),
                    "audio_mode": cand.audio_mode,
                    "storage": eff_storage,
                }
            )
    finally:
        m.Magi2Transformer.forward = orig_tf_fwd
        m.attention_with_sinks = orig_m_sinks
        m._rba_cache_compact_at = False
        if sparse_eng is not None:
            sparse_eng.kv_capture_hook = prev_sparse_cap
        for bm, orig_bs in orig_bf16_sinks:
            if orig_bs is not None:
                bm.fast_attention_with_sinks = orig_bs
        if w2_mod is not None and orig_w2_raw is not None:
            w2_mod.w2_run_raw_attn_lse = orig_w2_raw
        _release_gpu_kv_ring()
        if use_async_kv and kv_copy_stream is not None:
            kv_copy_stream.synchronize()
        d2h_events.clear()
        state["kv_cache"].clear()
        state["secant_before"] = None
        state["secant_pending"].clear()
        state["at_rope_sharded"] = None
        state["at_ctx"] = None
        v_engine.hist.clear()
        obs_free_pool.clear()
        if a_engine is not None:
            a_engine.hist.clear()
