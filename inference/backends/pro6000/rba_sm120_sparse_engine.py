# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""SM120 Blackwell Sparse Attention Engine for MAGI-2 (`rba_sm120_sparse_engine`).

Self-contained SM120 sparse attention runtime adapted to 8x and 1x NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7,
`sm_120a`, dual-socket PCIe without NVLink):
  1. Resolution-, Duration-, and Task-Agnostic Dynamic Modality Handling:
     - Infers `VIDEO`, `AUDIO`, and `TEXT` token spans dynamically from `Magi2Transformer` `modality` /
       `ForwardContext` (`4s 720p ~94K`, `10s 540p ~58K`, `10s 720p ~227K`, T2V / I2V / Mixed-ref) with
       zero hardcoded spatial-temporal grids.
  2. L1 Partition (`compute_cov_metric` + `cov_aligned_kmeans`):
     - Full-covariance Mahalanobis block-aligned k-means with greedy nearest-neighbor TSP centroid tour ordering,
       using 1D-safe Triton grids and `tl.int64` pointer arithmetic for `L = 227K+` within SM120's 99 KB SMEM cap.
     - Cross-step warm-start (`cold_iters = 10`, `warm_iters = 1` every `update_every = 2` steps) with automatic
       step-jump detection when combined with step caching (`if step_idx - prev_step_idx > 1`: subsampled
       refinement + covariance metric refresh).
     - All persistent cluster states remain 100% GPU-resident (`< 0.65 GiB` across 40 layers) so single-card
       `1xPRO 6000` dedicates 100% of PCIe bandwidth to NVFP4 weight DMA prefetch.
  3. L1 Selection (2-Prototype FP8 Sub-Q + Zero-Sync Floored Cross-Head KKT + 8:1 GQA Group-Shared Routing):
     - 1-iteration PC-pair 2-prototype Sub-Q (`subq_mode="pc"`) scored in FP8 E4M3 with exact per-prototype
       `lse_delta = lse0 - lse1` and optional `beta_kbias * log||v_k - v_mean||` (default `0.0`).
     - Zero-sync GPU 24-iteration histogram bisection Cross-Head KKT with mandatory `d_head_min` (`0.18..0.20`)
       hard floor and `+ log||v_h||` (`kkt_cross_vnorm=True`) calibration preventing low-norm head starvation.
     - Optional 8:1 GQA group-shared routing (`gqa_shared_routing=True` or `"perm_only"`).
  4. L1 Tail Compensation & Modality Hard Guard:
     - In-place Bivariate Truncated-Normal MGF (`correct_tail_bias_`, `mode="trunc_normal"`, `tn_bivar=True`,
       `tn_rho=1.0`, `tn_c_sig=1.5`) updating both `O_corr` and natural-log `base_e_lse = LSE_sparse + ln(1 + tail_mass)`
       prior to learnable `sinks` rescaling (`sigmoid(base_e_lse - s_h)`).
     - Exact dense `AUDIO + TEXT` protection (`dense_non_video=True`) executed sequentially on the main CUDA stream
       plus mandatory non-video K-block pinning (never spawning a secondary CUDA stream).
  5. Open-L2 Budget Allocator & Single-Card `T_DMA` Overlap Floor:
     - Exact FP64 cost-weighted clamped allocator (`budget.allocate`), supporting `dense_steps in {1, 2, 3}`,
       boundary layer protection (`layer 0` and `layer 39`), smooth probe-calibrated `layer_factors [40]`,
       cache-mode-aware `step_factors [16]` (`cache=0` vs anchor-boosted `w8s5` `{7, 9, 12}`), and single-card
       `d >= d_overlap_floor(t_dma_ms)` clamping.
  6. Runtime Hooks (`install_sparse_magi2` / `uninstall_sparse_magi2`):
     - Composes cleanly with both Ulysses-8 (`w2_run_raw_attn_lse` / `attention_with_sinks`) and `handles_dist=True`
       8:1 GQA KV-only PCIe exchange (`allgather_kv_bf16`, `allgather_kv_fp8`, `ring_kv`), integrating sibling
       `rba_sm120_sparse_kernels` and `rba_sm120_sparse_l4` with self-contained Triton/PyTorch fallbacks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import math
from numbers import Real
from operator import index
import os
import sys
import threading
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

try:
    from . import rba_sm120_sparse_kernels as _w6_kernels
except ImportError:
    try:
        import rba_sm120_sparse_kernels as _w6_kernels
    except ImportError:
        _w6_kernels = None

try:
    from . import rba_sm120_sparse_l4 as _w6_l4
except ImportError:
    try:
        import rba_sm120_sparse_l4 as _w6_l4
    except ImportError:
        _w6_l4 = None


VIDEO_MOD = 0
AUDIO_MOD = 1
TEXT_MOD = 2

FP8_MAX = 448.0
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_KMEANS_TOL = 1e-4

W8S5_SKIP_STEPS: frozenset[int] = frozenset({8, 10, 11, 13, 14})


class Refused(ValueError):
    """Raised when an invalid configuration, tensor shape, or infeasible budget is supplied."""


SparseEngineError = Refused


def _has_fp8_dtype() -> bool:
    return hasattr(torch, "float8_e4m3fn")


def _gpu_triton(x: Tensor) -> bool:
    return HAS_TRITON and x.is_cuda


# ===========================================================================
# 1. Core Layouts, Open-L2 FP64 Budget Allocator (`budget.allocate`) & Schedules
# ===========================================================================


@dataclass(frozen=True)
class SideLayout:
    """Block-aligned token permutation layout for Q or K."""

    perm: Tensor     # [B, H, L] int32
    offsets: Tensor  # [1, 1, n_blks + 1] int32
    block: int = 128


@dataclass(frozen=True)
class BlockSelection:
    """Selected K-block indices per Q-block with per-head density telemetry."""

    idx: Tensor                            # [B, Hq, nq, max_k] int32, ascending, -1 padded
    count: Tensor                          # [B, Hq, nq] int32
    attended_mask: Optional[Tensor] = None # [B, Hq, nq, nk] bool
    head_densities: Optional[Tensor] = None  # [B, Hq] fp32
    tau_h: Optional[Tensor] = None         # [B, Hq] fp32
    th_raw: Optional[Tensor] = None        # [B, Hq, nq] fp32


_FIXED_OFFS_CACHE: dict[tuple[int, int, str], Tensor] = {}


def fixed_side_offsets(L: int, block: int, device: torch.device | str) -> Tensor:
    key = (int(L), int(block), str(device))
    offs = _FIXED_OFFS_CACHE.get(key)
    if offs is None:
        n_blks = (L + block - 1) // block if L > 0 else 0
        offs = torch.arange(0, (n_blks + 1) * block, block, device=device, dtype=torch.int32).clamp_max(L).view(1, 1, -1)
        if len(_FIXED_OFFS_CACHE) >= 32:
            _FIXED_OFFS_CACHE.clear()
        _FIXED_OFFS_CACHE[key] = offs
    return offs


def per_row(value: float | Tensor, B: int, H: int, nq: int, device: Any) -> Tensor:
    """A budget (float, [H] or [B, H, nq]) broadcast as fp32 [B, H, nq]."""
    v = torch.as_tensor(value, dtype=torch.float32, device=device)
    if v.ndim == 1:
        v = v.view(1, H, 1)
    elif v.ndim == 2:
        v = v.view(B, H, 1)
    return v.expand(B, H, nq)


def blocks_per_row(density: float | Tensor, B: int, H: int, nq: int, nk: int, device: Any) -> Tensor:
    """K blocks per Q block: round(density * nk), clamped to [1, nk]."""
    return (per_row(density, B, H, nq, device) * nk).round().clamp(1, max(1, nk)).to(torch.int32)


def tokens_per_row(density: float, Lk: int, tile: int = 128) -> int:
    """K tokens per Q block: density * Lk rounded up to a multiple of `tile`, clamped to [tile, Lk]."""
    if Lk <= 0:
        return 0
    tokens = max(1, math.ceil(float(density) * Lk))
    return min(((tokens + tile - 1) // tile) * tile, Lk)


def constant(kind: str, value: float) -> float:
    if kind == "threshold":
        if not math.isfinite(value):
            raise Refused(f"a threshold budget is a finite number, got {value}")
    elif kind not in ("density", "mass") or not (0.0 <= value <= 1.0):
        raise Refused(f"budget must be density or mass in [0, 1], or a threshold, got {kind} {value}")
    return float(value)


def _index(value: Any, name: str) -> int:
    try:
        if isinstance(value, bool) or getattr(value, "dtype", None) == torch.bool:
            raise TypeError
        i = index(value)
    except TypeError as exc:
        raise Refused(f"{name} requires integer indices") from exc
    if i < 0:
        raise Refused(f"{name} requires nonnegative indices")
    return i


def layer_set(spec: Any, *, limit: Optional[int] = None) -> frozenset[int]:
    """5, '3-7' (inclusive), '0-3,7' or a sequence of them -> frozenset[int]."""
    if spec is None:
        return frozenset()
    if isinstance(spec, (list, tuple, set, frozenset)):
        if not spec:
            return frozenset()
        return frozenset().union(*(layer_set(s, limit=limit) for s in spec))
    indices: set[int] = set()
    parts = [p for p in spec.split(",") if p.strip()] if isinstance(spec, str) else [spec]
    for part in parts:
        if isinstance(part, str):
            lo, sep, hi = part.strip().partition("-")
            hi = hi if sep else lo
            if not lo.strip().isdecimal() or not hi.strip().isdecimal() or int(lo) > int(hi):
                raise Refused(f"invalid index range {part!r}")
            start, end = int(lo), int(hi)
        else:
            start = end = _index(part, "range")
        if limit is not None and end >= limit:
            raise Refused(f"index {end} outside [0, {limit})")
        indices.update(range(start, end + 1))
    return frozenset(indices)


def _is_real(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_is_real(item) for item in value)
    if isinstance(value, Real):
        return not isinstance(value, bool)
    raw = torch.as_tensor(value)
    return raw.dtype != torch.bool and not raw.is_complex()


def _fp64(value: Any, name: str, device: Any = None) -> Tensor:
    try:
        if not _is_real(value):
            raise TypeError
        x = torch.as_tensor(value, dtype=torch.float64, device=device).detach()
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise Refused(f"{name} must contain real numbers") from exc
    if not x.numel() or not bool(x.isfinite().all().item()):
        raise Refused(f"{name} must be nonempty and finite")
    return x


def allocate(weights: Any, target: Any, lo: Any = 0.0, hi: Any = 1.0, cost: Any = None) -> Tensor:
    """Return exact FP64 `clamp(scale * weights, lo, hi)` with cost-weighted mean `target`.

    Uses power-of-two exponent bracketing + exact FP64 bisection for clamped budget allocation.
    """
    weights_t = _fp64(weights, "weights")
    target_t = _fp64(target, "target", weights_t.device)
    if target_t.ndim:
        raise Refused("target must be a scalar")
    target_f = float(target_t.item())

    def broadcast(val: Any, name: str) -> Tensor:
        x = _fp64(val, name, weights_t.device)
        try:
            return x.expand_as(weights_t)
        except RuntimeError as exc:
            raise Refused(f"{name} must broadcast to weights.shape {tuple(weights_t.shape)}") from exc

    lo_t, hi_t = broadcast(lo, "lo"), broadcast(hi, "hi")
    cost_t = broadcast(1.0 if cost is None else cost, "cost")
    if bool((weights_t <= 0).any().item()) or bool((cost_t <= 0).any().item()):
        raise Refused("weights and cost must be positive")
    if bool(((lo_t < 0) | (lo_t > hi_t) | (hi_t > 1)).any().item()):
        raise Refused("bounds must satisfy 0 <= lo <= hi <= 1")

    cost_t = torch.ldexp(cost_t, 1 - torch.frexp(cost_t.max()).exponent)
    total_cost = cost_t.sum()

    def mean(d: Tensor) -> float:
        base = d.min()
        return float((base + (cost_t * (d - base)).sum() / total_cost).item())

    minimum, maximum = mean(lo_t), mean(hi_t)
    if not (minimum <= target_f <= maximum):
        raise Refused(f"infeasible target {target_f} outside cost-weighted bounds [{minimum}, {maximum}]")
    if target_f == minimum:
        return lo_t.clone()
    if target_f == maximum:
        return hi_t.clone()

    fraction, exponent = torch.frexp(weights_t)

    def scaled(multiplier: float, power: int) -> Tensor:
        return torch.ldexp(fraction * multiplier, exponent + power).clamp(lo_t, hi_t)

    low_power = -1075 - int(exponent.max().item())
    high_power = 1 - int(exponent.min().item())
    while high_power - low_power > 1:
        power = (low_power + high_power) // 2
        if mean(scaled(1.0, power)) < target_f:
            low_power = power
        else:
            high_power = power

    left, right = 1.0, 2.0
    while True:
        mid = (left + right) / 2.0
        d = scaled(mid, low_power)
        actual = mean(d)
        if actual == target_f or mid in (left, right):
            return d
        if actual < target_f:
            left = mid
        else:
            right = mid


budget = SimpleNamespace(
    allocate=allocate,
    blocks_per_row=blocks_per_row,
    tokens_per_row=tokens_per_row,
    per_row=per_row,
    constant=constant,
    layer_set=layer_set,
)


def normalize_step_cache_mode(mode: Optional[str] = None) -> str:
    """Return one of the two frozen step-cache presets: `'0'` (16-step pure sparse) or `'w8s5'` (fixed 11-step cache+sparse)."""
    raw = (os.environ.get("MAGI2_STEP_CACHE", "0") if (mode is None or mode == "auto") else mode).strip().lower()
    if raw in ("", "0", "off", "false", "none", "lossless", "full"):
        return "0"
    if raw in ("w8s5", "cache_w8s5", "1", "on", "true"):
        return "w8s5"
    raise Refused(f"Unsupported step_cache_mode={mode!r}; frozen cache presets are '0' and 'w8s5'")


def get_skip_steps(num_steps: int, step_cache_mode: str = "0") -> frozenset[int]:
    mode = normalize_step_cache_mode(step_cache_mode)
    if mode == "0" or num_steps < 12:
        return frozenset()
    if num_steps == 16:
        return W8S5_SKIP_STEPS
    warmup = num_steps // 2
    skips: set[int] = set()
    i = warmup
    while i < num_steps - 1:
        skips.add(i)
        if i + 2 < num_steps - 1:
            skips.add(i + 2)
        i += 3
    skips.discard(num_steps - 1)
    return frozenset(skips)


def _smooth_1d(vals: list[float], passes: int = 2) -> list[float]:
    n = len(vals)
    if n <= 2:
        return list(vals)
    cur = list(vals)
    for _ in range(passes):
        nxt = [0.0] * n
        nxt[0] = 0.75 * cur[0] + 0.25 * cur[1]
        nxt[-1] = 0.25 * cur[-2] + 0.75 * cur[-1]
        for i in range(1, n - 1):
            nxt[i] = 0.20 * cur[i - 1] + 0.60 * cur[i] + 0.20 * cur[i + 1]
        cur = nxt
    mean_v = sum(cur) / max(len(cur), 1)
    return [max(0.25, v / max(mean_v, 1e-8)) for v in cur]


def default_layer_factors(
    num_layers: int = 40,
    layer_sensitivities: Optional[list[float] | tuple[float, ...]] = None,
    *,
    gamma: float = 0.45,
) -> tuple[float, ...]:
    """Synthesize smooth Open-L2 `layer_factors [num_layers]` from probe `rel_l1` or calibrated U-profile."""
    if num_layers <= 0:
        raise Refused(f"num_layers must be > 0, got {num_layers}")
    if layer_sensitivities is not None and len(layer_sensitivities) == num_layers:
        eps = 1e-8
        pos = [max(float(s), eps) for s in layer_sensitivities]
        med = sorted(pos)[len(pos) // 2]
        raw = [min(2.2, max(0.50, (v / max(med, eps)) ** gamma)) for v in pos]
        return tuple(round(v, 5) for v in _smooth_1d(raw, passes=2))

    # Calibrated MAGI-2 U-profile: protects early multimodal/spatial-structure layers (1..5) and
    # late fine-detail refinement layers (num_layers-6 .. num_layers-2) around dense layers {0, num_layers-1}.
    raw = []
    for l_idx in range(num_layers):
        u = l_idx / max(1, num_layers - 1)
        early = 0.42 * math.exp(-l_idx / 4.0)
        late = 0.55 * math.exp(-(num_layers - 1 - l_idx) / 3.5)
        base = 0.84 + early + late + 0.06 * math.cos(math.pi * u)
        raw.append(base)
    return tuple(round(v, 5) for v in _smooth_1d(raw, passes=1))


def default_step_factors(
    num_steps: int = 16,
    step_cache_mode: str = "0",
    *,
    dense_steps: int = 2,
    step_sensitivities: Optional[list[float] | tuple[float, ...]] = None,
    gamma: float = 0.45,
) -> tuple[float, ...]:
    """Synthesize cache-mode-aware `step_factors [num_steps]`:
      - `MAGI2_STEP_CACHE=0`: front-loaded early steps + final-step protected schedule.
      - `MAGI2_STEP_CACHE=w8s5`: anchor-boosted schedule boosting anchor steps `{7, 9, 12}` (especially `9` & `12`,
        each carrying 3 reused steps!) and compressing single-step transition steps `{2..6}`.
    """
    if num_steps <= 0:
        raise Refused(f"num_steps must be > 0, got {num_steps}")
    mode = normalize_step_cache_mode(step_cache_mode)
    skips = get_skip_steps(num_steps, mode)

    if mode == "w8s5" and num_steps == 16:
        # Carry counts in w8s5: steps 0..6 -> 1x, 7 -> 2x ({7,8}), 9 -> 3x ({9,10,11}), 12 -> 3x ({12,13,14}), 15 -> final
        base_w8s5 = [
            1.35, 1.25,  # 0, 1 (usually dense via dense_steps >= 2)
            0.84, 0.78, 0.75, 0.74, 0.78,  # 2..6 transition steps (compressed!)
            1.24,        # 7: 2-step anchor ({7, 8})
            1.00,        # 8: skipped
            1.46,        # 9: 3-step anchor ({9, 10, 11}) - boosted!
            1.00, 1.00,  # 10, 11: skipped
            1.50,        # 12: 3-step anchor ({12, 13, 14}) - boosted!
            1.00, 1.00,  # 13, 14: skipped
            1.34,        # 15: final detail-locking anchor step!
        ]
        if step_sensitivities is not None and len(step_sensitivities) == 16:
            active_s = [max(float(step_sensitivities[i]), 1e-8) for i in range(16) if i not in skips and i >= dense_steps]
            med = sorted(active_s)[len(active_s) // 2] if active_s else 1.0
            for i in range(16):
                if i not in skips and i >= dense_steps:
                    mult = min(1.35, max(0.75, (max(float(step_sensitivities[i]), 1e-8) / med) ** (0.5 * gamma)))
                    base_w8s5[i] *= mult
        return tuple(round(v, 5) for v in base_w8s5)

    # Mode "0" (or general step count): front-loaded + final-step protected
    factors: list[float] = []
    for s_idx in range(num_steps):
        if s_idx in skips:
            factors.append(1.0)
            continue
        u = s_idx / max(1, num_steps - 1)
        front = 0.42 * math.exp(-max(0, s_idx - dense_steps) / 2.8)
        tail = 0.40 * math.exp(-(num_steps - 1 - s_idx) / 1.8)
        val = 0.80 + front + tail
        if mode == "w8s5":
            # General w8s5 anchor boost: boost any active step immediately preceding skipped step(s)
            carry = 1
            nxt = s_idx + 1
            while nxt < num_steps and nxt in skips:
                carry += 1
                nxt += 1
            if carry > 1:
                val *= 1.0 + 0.24 * (carry - 1)
            elif s_idx >= dense_steps and s_idx < num_steps - 1:
                val *= 0.82
        factors.append(val)

    if step_sensitivities is not None and len(step_sensitivities) == num_steps:
        active_s = [max(float(step_sensitivities[i]), 1e-8) for i in range(num_steps) if i not in skips and i >= dense_steps]
        med = sorted(active_s)[len(active_s) // 2] if active_s else 1.0
        for i in range(num_steps):
            if i not in skips and i >= dense_steps:
                factors[i] *= min(1.40, max(0.70, (max(float(step_sensitivities[i]), 1e-8) / med) ** gamma))

    return tuple(round(v, 5) for v in factors)


def compute_dma_overlap_floor(
    t_dma_ms: float,
    t_dense_attn_ms: float,
    *,
    t_overhead_ms: float = 0.0,
    t_non_attn_ms: float = 0.0,
    min_floor: float = 0.05,
    max_floor: float = 1.0,
) -> float:
    """Compute Single-Card `1xPRO 6000` PCIe NVFP4 weight-DMA overlap density floor `d_overlap_floor(t_dma_ms)`.

    When per-layer H2D weight prefetch takes `t_dma_ms`, compressing attention faster than
    `t_dma_ms - t_non_attn_ms` yields zero wall-clock gain while degrading visual fidelity.
    """
    if t_dma_ms <= 0.0 or t_dense_attn_ms <= 0.0:
        return 0.0
    avail_attn_ms = max(0.0, float(t_dma_ms) - float(t_non_attn_ms) - float(t_overhead_ms))
    raw_d = avail_attn_ms / max(float(t_dense_attn_ms), 1e-4)
    lo = max(0.0, min(1.0, float(min_floor)))
    hi = max(lo, min(1.0, float(max_floor)))
    return float(min(hi, max(lo, raw_d)))


def build_open_l2_density_grid(
    target_density: float,
    *,
    num_steps: int = 16,
    num_layers: int = 40,
    dense_steps: int = 2,
    dense_layers: Any = (0, 39),
    protect_boundary_layers: bool = True,
    step_cache_mode: str = "0",
    layer_factors: Optional[list[float] | tuple[float, ...]] = None,
    step_factors: Optional[list[float] | tuple[float, ...]] = None,
    d_min: float = 0.04,
    d_max: float = 0.96,
    dma_overlap_floor: float = 0.0,
) -> Tensor:
    """Build `[num_steps, num_layers]` FP64 density schedule via `budget.allocate`.

    - Dense steps `0 .. dense_steps - 1` and `dense_layers` (always including `0` and `num_layers - 1` when
      `protect_boundary_layers=True`) are set to `1.0`.
    - Skipped `w8s5` steps are set to `0.0` and excluded from active `budget.allocate` entries.
    - Active sparse `(step, layer)` entries have exact mean `max(target_density, dma_overlap_floor)` in FP64.
    """
    if not (0.0 < float(target_density) <= 1.0):
        raise Refused(f"target_density must be in (0, 1], got {target_density}")
    eff_target = max(float(target_density), min(1.0, max(0.0, float(dma_overlap_floor))))
    if eff_target >= 1.0:
        return torch.ones((num_steps, num_layers), dtype=torch.float64)

    d_layers = set(layer_set(dense_layers, limit=num_layers))
    if protect_boundary_layers and num_layers >= 1:
        d_layers.add(0)
        d_layers.add(num_layers - 1)

    mode = normalize_step_cache_mode(step_cache_mode)
    skips = get_skip_steps(num_steps, mode)
    lf = list(layer_factors) if (layer_factors is not None and len(layer_factors) == num_layers) else list(
        default_layer_factors(num_layers)
    )
    sf = list(step_factors) if (step_factors is not None and len(step_factors) == num_steps) else list(
        default_step_factors(num_steps, mode, dense_steps=dense_steps)
    )

    grid = torch.ones((num_steps, num_layers), dtype=torch.float64)
    for s_idx in skips:
        if 0 <= s_idx < num_steps:
            grid[s_idx, :] = 0.0

    active_coords: list[tuple[int, int]] = []
    active_weights: list[float] = []
    for s_idx in range(num_steps):
        if s_idx in skips or s_idx < int(dense_steps):
            continue
        for l_idx in range(num_layers):
            if l_idx in d_layers:
                continue
            active_coords.append((s_idx, l_idx))
            active_weights.append(max(1e-4, float(sf[s_idx]) * float(lf[l_idx])))

    if not active_coords:
        return grid

    lo_eff = min(eff_target, max(0.01, float(d_min), float(dma_overlap_floor)))
    hi_eff = max(eff_target, min(1.0, float(d_max)))
    alloc = allocate(active_weights, target=eff_target, lo=lo_eff, hi=hi_eff)
    for idx_flat, (s_idx, l_idx) in enumerate(active_coords):
        grid[s_idx, l_idx] = alloc[idx_flat]
    return grid


# ===========================================================================
# 2. L1 Partition: Full-Covariance Mahalanobis `cov_aligned_kmeans` (1D & int64)
# ===========================================================================


if HAS_TRITON:

    @triton.jit
    def _strided_segment_means_1d_kernel(X, OUT, K, run, H, sx_b, sx_l, sx_h, D: tl.constexpr, T: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        seg = g % K
        b = bh // H
        h = bh % H
        r0 = seg * run
        d = tl.arange(0, D).to(tl.int64)
        base = X + b * tl.cast(sx_b, tl.int64) + h * tl.cast(sx_h, tl.int64)
        sxl64 = tl.cast(sx_l, tl.int64)
        acc = tl.zeros([D], dtype=tl.float32)
        for p in range(0, run, T):
            off = p + tl.arange(0, T)
            m = off < run
            tok = (r0 + off).to(tl.int64)
            v = tl.load(base + tok[:, None] * sxl64 + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(v, axis=0)
        run_f = (run + tl.zeros((), dtype=tl.int32)).to(tl.float32)
        denom = tl.maximum(run_f, 1.0)
        tl.store(OUT + g * D + d, (acc / denom).to(OUT.dtype.element_ty))

    @triton.jit
    def _mahal_c2_csq_1d_kernel(
        C_IN, M_IN, C2_OUT, CSQ_OUT, n_tiles_k, K: tl.constexpr, D: tl.constexpr, BM: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // n_tiles_k
        bid_m = pid % n_tiles_k
        rm = (bid_m * BM + tl.arange(0, BM)).to(tl.int64)
        mm = rm < K
        c_base = C_IN + bh * (K * D)
        m_base = M_IN + bh * (D * D)
        HALF: tl.constexpr = D // 2
        d0 = tl.arange(0, HALF).to(tl.int64)
        d1 = (HALF + tl.arange(0, HALF)).to(tl.int64)
        acc0 = tl.zeros([BM, HALF], dtype=tl.float32)
        acc1 = tl.zeros([BM, HALF], dtype=tl.float32)
        for k0 in range(0, D, 32):
            kk = (k0 + tl.arange(0, 32)).to(tl.int64)
            c_sub = tl.load(c_base + rm[:, None] * D + kk[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
            m0 = tl.load(m_base + kk[:, None] * D + d0[None, :]).to(tl.float32)
            m1 = tl.load(m_base + kk[:, None] * D + d1[None, :]).to(tl.float32)
            acc0 += tl.dot(c_sub, m0, allow_tf32=True)
            acc1 += tl.dot(c_sub, m1, allow_tf32=True)
        c0 = tl.load(c_base + rm[:, None] * D + d0[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        c1 = tl.load(c_base + rm[:, None] * D + d1[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        csq = tl.sum(c0 * acc0, axis=1) + tl.sum(c1 * acc1, axis=1)
        tl.store(CSQ_OUT + bh * K + rm, csq, mask=mm)
        tl.store(C2_OUT + (bh * K + rm[:, None]) * D + d0[None, :], (-2.0 * acc0).to(C2_OUT.dtype.element_ty), mask=mm[:, None])
        tl.store(C2_OUT + (bh * K + rm[:, None]) * D + d1[None, :], (-2.0 * acc1).to(C2_OUT.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _assign_mahal_1d_kernel(
        X, TOK_IDX, C2, CSQ, LABELS,
        L, K, H, pin_first, n_tiles_l,
        sx_b, sx_l, sx_h,
        HAS_IDX: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        """1D-grid SM120-safe Mahalanobis nearest-centroid assignment (`BN=64, BK=64, num_stages=2` -> 48 KB SMEM)."""
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // n_tiles_l
        tile_l = pid % n_tiles_l
        b = bh // H
        h = bh % H
        rn = (tile_l * BN + tl.arange(0, BN)).to(tl.int64)
        m_n = rn < L
        if HAS_IDX:
            tok = tl.load(TOK_IDX + rn, mask=m_n, other=0).to(tl.int64)
        else:
            tok = rn + pin_first
        rd = tl.arange(0, D).to(tl.int64)
        x_base = X + b * tl.cast(sx_b, tl.int64) + h * tl.cast(sx_h, tl.int64)
        sxl64 = tl.cast(sx_l, tl.int64)
        x_tile = tl.load(x_base + tok[:, None] * sxl64 + rd[None, :], mask=m_n[:, None], other=0.0)

        best_val = tl.full([BN], float("inf"), dtype=tl.float32)
        best_idx = tl.zeros([BN], dtype=tl.int32)
        c2_bh = C2 + bh * (tl.cast(K, tl.int64) * D)
        csq_bh = CSQ + bh * tl.cast(K, tl.int64)

        for k0 in range(0, K, BK):
            rk = (k0 + tl.arange(0, BK)).to(tl.int64)
            m_k = rk < K
            c2_tile = tl.load(c2_bh + rk[:, None] * D + rd[None, :], mask=m_k[:, None], other=0.0)
            csq_v = tl.load(csq_bh + rk, mask=m_k, other=float("inf"))
            scores = tl.dot(x_tile, tl.trans(c2_tile), out_dtype=tl.float32) + csq_v[None, :]
            scores = tl.where(m_k[None, :], scores, float("inf"))
            loc_min = tl.min(scores, axis=1)
            loc_arg = tl.argmin(scores, axis=1).to(tl.int32) + k0
            better = loc_min < best_val
            best_val = tl.where(better, loc_min, best_val)
            best_idx = tl.where(better, loc_arg, best_idx)

        tl.store(LABELS + bh * tl.cast(L, tl.int64) + rn, best_idx, mask=m_n)

    @triton.jit
    def _greedy_tsp_from_dot_1d_kernel(NEG2DOT, CSQ, ORDER, K: tl.constexpr, BK: tl.constexpr):
        bh = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, BK)
        valid = j < K
        csq = tl.load(CSQ + bh * K + j, mask=valid, other=0.0)
        base = NEG2DOT + bh * (K * K)
        inv_k = 1.0 / K
        row_mean = tl.zeros([BK], dtype=tl.float32)
        for i in range(K):
            row_mean += tl.load(base + tl.cast(i, tl.int64) * K + j, mask=valid, other=0.0).to(tl.float32)
        start_sc = tl.where(valid, csq + row_mean * inv_k, -1e30)
        curr = tl.argmax(start_sc, axis=0).to(tl.int32)
        visited = ~valid
        obase = ORDER + bh * K
        for step in range(K):
            tl.store(obase + step, curr)
            visited = visited | (j == curr)
            row = tl.load(base + curr.to(tl.int64) * K + j, mask=valid, other=float("inf")).to(tl.float32) + csq
            row = tl.where(visited, float("inf"), row)
            curr = tl.argmin(row, axis=0).to(tl.int32)

    @triton.jit
    def _gather_centroids3_1d_kernel(C_IN, C2_IN, CSQ_IN, ORDER, C_OUT, C2_OUT, CSQ_OUT, K, D: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        src = tl.load(ORDER + g).to(tl.int64)
        d = tl.arange(0, D).to(tl.int64)
        src_g = bh * K + src
        tl.store(C_OUT + g * D + d, tl.load(C_IN + src_g * D + d))
        tl.store(C2_OUT + g * D + d, tl.load(C2_IN + src_g * D + d))
        tl.store(CSQ_OUT + g, tl.load(CSQ_IN + src_g))

    @triton.jit
    def _seg_first_op(lab_a, pos_a, lab_b, pos_b):
        return lab_b, tl.where(lab_a == lab_b, pos_a, pos_b)

    @triton.jit
    def _single_hist_1d_kernel(LAB, TC, Lv, nchunks, K: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // nchunks
        cid = pid % nchunks
        r = cid * CHUNK + tl.arange(0, CHUNK).to(tl.int64)
        m = r < Lv
        lab = tl.load(LAB + bh * tl.cast(Lv, tl.int64) + r, mask=m, other=0)
        h = tl.histogram(lab, BK, mask=m)
        k = tl.arange(0, BK).to(tl.int64)
        tl.store(TC + (bh * nchunks + cid) * K + k, h, mask=k < K)

    @triton.jit
    def _single_scan_flat_1d_kernel(TC, TO, CNT, BASE, nchunks, K: tl.constexpr, BK: tl.constexpr):
        bh = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, BK).to(tl.int64)
        m = k < K
        acc = tl.zeros([BK], dtype=tl.int32)
        for c in range(0, nchunks):
            idx = (bh * nchunks + c) * K + k
            v = tl.load(TC + idx, mask=m, other=0)
            tl.store(TO + idx, acc, mask=m)
            acc += v
        tl.store(CNT + bh * K + k, acc, mask=m)
        base = tl.cumsum(acc, axis=0) - acc
        tl.store(BASE + bh * K + k, base, mask=m)

    @triton.jit
    def _single_scan_flat_inplace_1d_kernel(TC, CNT, BASE, nchunks, K: tl.constexpr, BK: tl.constexpr):
        """In-place deterministic chunk scan (halves memory traffic and eliminates `to` buffer)."""
        bh = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, BK).to(tl.int64)
        m = k < K
        acc = tl.zeros([BK], dtype=tl.int32)
        for c in range(0, nchunks):
            idx = (bh * nchunks + c) * K + k
            v = tl.load(TC + idx, mask=m, other=0)
            tl.store(TC + idx, acc, mask=m)
            acc += v
        tl.store(CNT + bh * K + k, acc, mask=m)
        base = tl.cumsum(acc, axis=0) - acc
        tl.store(BASE + bh * K + k, base, mask=m)

    @triton.jit
    def _q_aligned_perm_only_1d_kernel(
        Q_ptr, PERM_ptr, QP_ptr,
        L_pad, n_tiles_l, Hq,
        sq_b, sq_l, sq_h,
        sp_b, sp_h,
        sqp_b, sqp_l, sqp_h,
        TILE: tl.constexpr, D: tl.constexpr,
    ):
        """1-launch fused Q aligned gather-permute directly into `[B, L_pad, Hq, D]` for per-KV-group streaming."""
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // n_tiles_l
        tid = pid % n_tiles_l
        b = bh // Hq
        h = bh % Hq
        r = (tid * TILE + tl.arange(0, TILE)).to(tl.int64)
        in_b = r < L_pad
        src = tl.load(PERM_ptr + b * tl.cast(sp_b, tl.int64) + h * tl.cast(sp_h, tl.int64) + r, mask=in_b, other=-1)
        valid = in_b & (src >= 0)
        src64 = tl.where(valid, src, 0).to(tl.int64)
        rd = tl.arange(0, D).to(tl.int64)
        qx = tl.load(
            Q_ptr + b * tl.cast(sq_b, tl.int64) + src64[:, None] * tl.cast(sq_l, tl.int64) + h * tl.cast(sq_h, tl.int64) + rd[None, :],
            mask=valid[:, None], other=0.0,
        )
        tl.store(
            QP_ptr + b * tl.cast(sqp_b, tl.int64) + r[:, None] * tl.cast(sqp_l, tl.int64) + h * tl.cast(sqp_h, tl.int64) + rd[None, :],
            qx, mask=in_b[:, None],
        )

    @triton.jit
    def _kv_aligned_perm_1d_kernel(
        K_ptr, V_ptr, PERM_ptr, KP_ptr, VP_ptr,
        Lk_pad, n_tiles_l, Hk,
        sk_b, sk_l, sk_h,
        sv_b, sv_l, sv_h,
        sp_b, sp_h,
        skp_b, skp_l, skp_h,
        TILE: tl.constexpr, D: tl.constexpr,
    ):
        """1-launch fused coalesced KV aligned gather-permute directly into `[B, Lk_pad, Hk, D]`."""
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // n_tiles_l
        tid = pid % n_tiles_l
        b = bh // Hk
        h = bh % Hk
        r = (tid * TILE + tl.arange(0, TILE)).to(tl.int64)
        in_b = r < Lk_pad
        src = tl.load(PERM_ptr + b * tl.cast(sp_b, tl.int64) + h * tl.cast(sp_h, tl.int64) + r, mask=in_b, other=-1)
        valid = in_b & (src >= 0)
        src64 = tl.where(valid, src, 0).to(tl.int64)
        rd = tl.arange(0, D).to(tl.int64)
        kx = tl.load(
            K_ptr + b * tl.cast(sk_b, tl.int64) + src64[:, None] * tl.cast(sk_l, tl.int64) + h * tl.cast(sk_h, tl.int64) + rd[None, :],
            mask=valid[:, None], other=0.0,
        )
        vx = tl.load(
            V_ptr + b * tl.cast(sv_b, tl.int64) + src64[:, None] * tl.cast(sv_l, tl.int64) + h * tl.cast(sv_h, tl.int64) + rd[None, :],
            mask=valid[:, None], other=0.0,
        )
        dst_off = b * tl.cast(skp_b, tl.int64) + r[:, None] * tl.cast(skp_l, tl.int64) + h * tl.cast(skp_h, tl.int64) + rd[None, :]
        tl.store(KP_ptr + dst_off, kx, mask=in_b[:, None])
        tl.store(VP_ptr + dst_off, vx, mask=in_b[:, None])

    @triton.jit
    def _pack_keep_map_1d_kernel(
        KEEP_ptr, SEL_IDX_ptr, CNT_ptr,
        nk, max_sel_k,
        TILE: tl.constexpr,
    ):
        """100% deterministic 1-launch boolean mask -> ascending int32 index compaction (zero sort/topk)."""
        row = tl.program_id(0).to(tl.int64)
        k_base = KEEP_ptr + row * tl.cast(nk, tl.int64)
        out_base = SEL_IDX_ptr + row * tl.cast(max_sel_k, tl.int64)
        off_out = tl.zeros((), dtype=tl.int32)
        for c0 in range(0, nk, TILE):
            cols = c0 + tl.arange(0, TILE)
            in_k = cols < nk
            kv = tl.load(k_base + cols.to(tl.int64), mask=in_k, other=0)
            kept = in_k & (kv != 0)
            kept_i = kept.to(tl.int32)
            pos = off_out + tl.cumsum(kept_i, axis=0) - 1
            store_m = kept & (pos < max_sel_k)
            tl.store(out_base + pos.to(tl.int64), cols.to(tl.int32), mask=store_m)
            off_out += tl.sum(kept_i, axis=0)
        tl.store(CNT_ptr + row, off_out)
        neg1 = tl.full([TILE], -1, dtype=tl.int32)
        for p0 in range(0, max_sel_k, TILE):
            if p0 + TILE > off_out:
                p = p0 + tl.arange(0, TILE)
                pm = (p >= off_out) & (p < max_sel_k)
                tl.store(out_base + p.to(tl.int64), neg1, mask=pm)

    @triton.jit
    def _single_bitonic_flat_scatter_1d_kernel(
        LAB, TO, BASE, ORDER, Lv, nchunks, K: tl.constexpr, CHUNK: tl.constexpr, SHIFT: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // nchunks
        cid = pid % nchunks
        r0 = cid * CHUNK
        idx = tl.arange(0, CHUNK).to(tl.int32)
        r = r0 + idx.to(tl.int64)
        m = r < Lv
        lab = tl.load(LAB + bh * tl.cast(Lv, tl.int64) + r, mask=m, other=K).to(tl.int32)
        sp = tl.sort((lab << SHIFT) | idx)
        s_lab = sp >> SHIFT
        s_idx = sp & (CHUNK - 1)
        valid = s_lab < K
        _, run_start = tl.associative_scan((s_lab, idx), axis=0, combine_fn=_seg_first_op)
        rank_in_chunk = idx - run_start
        dst = (
            tl.load(BASE + bh * K + s_lab.to(tl.int64), mask=valid, other=0)
            + tl.load(TO + (bh * nchunks + cid) * K + s_lab.to(tl.int64), mask=valid, other=0)
            + rank_in_chunk
        )
        tl.store(ORDER + bh * tl.cast(Lv, tl.int64) + dst.to(tl.int64), (r0.to(tl.int32) + s_idx), mask=valid)

    @triton.jit
    def _kmeans_means_from_order_1d_kernel(
        X, ORDER, BASE, CNT, OLD_C, NEW_C, L, K, H, sx_b, sx_l, sx_h, D: tl.constexpr, T: tl.constexpr
    ):
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        b = bh // H
        h = bh % H
        n = tl.load(CNT + g)
        d = tl.arange(0, D).to(tl.int64)
        if n <= 0:
            tl.store(NEW_C + g * D + d, tl.load(OLD_C + g * D + d))
            return
        start = tl.load(BASE + g).to(tl.int64)
        base_x = X + b * tl.cast(sx_b, tl.int64) + h * tl.cast(sx_h, tl.int64)
        sxl64 = tl.cast(sx_l, tl.int64)
        base_o = ORDER + bh * tl.cast(L, tl.int64) + start
        acc = tl.zeros([D], dtype=tl.float32)
        for p in range(0, n, T):
            off = p + tl.arange(0, T)
            m = off < n
            tok = tl.load(base_o + off.to(tl.int64), mask=m, other=0).to(tl.int64)
            xv = tl.load(base_x + tok[:, None] * sxl64 + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(xv, axis=0)
        tl.store(NEW_C + g * D + d, (acc / n.to(tl.float32)).to(NEW_C.dtype.element_ty))

    @triton.jit
    def _single_scan_align_1d_kernel(
        TC, TO, CNT, CB, RB, PERM, PIN_IDX, L, pin_first, nchunks,
        HAS_PIN_IDX: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, BLOCK: tl.constexpr, P_CHUNK: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        L64 = tl.cast(L, tl.int64)
        if pin_first > 0:
            for p0 in range(0, pin_first, P_CHUNK):
                p = p0 + tl.arange(0, P_CHUNK)
                mp = p < pin_first
                if HAS_PIN_IDX:
                    pv = tl.load(PIN_IDX + p.to(tl.int64), mask=mp, other=0).to(tl.int32)
                else:
                    pv = p.to(tl.int32)
                tl.store(PERM + bh * L64 + p.to(tl.int64), pv, mask=mp)
        k = tl.arange(0, BK).to(tl.int64)
        m = k < K
        acc = tl.zeros([BK], dtype=tl.int32)
        for c in range(0, nchunks):
            idx = (bh * nchunks + c) * K + k
            v = tl.load(TC + idx, mask=m, other=0)
            tl.store(TO + idx, acc, mask=m)
            acc += v
        tl.store(CNT + bh * K + k, acc, mask=m)
        full = (acc // BLOCK) * BLOCK
        rem = acc - full
        tot_core = tl.sum(full, axis=0)
        cb = tl.cumsum(full, axis=0) - full
        rb = tot_core + tl.cumsum(rem, axis=0) - rem
        tl.store(CB + bh * K + k, cb, mask=m)
        tl.store(RB + bh * K + k, rb, mask=m)

    @triton.jit
    def _single_bitonic_scatter_1d_kernel(
        LAB, TO, CNT, CB, RB, PERM, TOK_IDX, Lv, L, pin_first, nchunks,
        K: tl.constexpr, CHUNK: tl.constexpr, SHIFT: tl.constexpr, BLOCK: tl.constexpr, HAS_IDX: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // nchunks
        cid = pid % nchunks
        r0 = cid * CHUNK
        idx = tl.arange(0, CHUNK).to(tl.int32)
        r = r0 + idx.to(tl.int64)
        m = r < Lv
        lab = tl.load(LAB + bh * tl.cast(Lv, tl.int64) + r, mask=m, other=K).to(tl.int32)
        sp = tl.sort((lab << SHIFT) | idx)
        s_lab = sp >> SHIFT
        s_idx = sp & (CHUNK - 1)
        valid = s_lab < K
        _, run_start = tl.associative_scan((s_lab, idx), axis=0, combine_fn=_seg_first_op)
        rank_in_chunk = idx - run_start
        s_lab64 = s_lab.to(tl.int64)
        pos_in_c = tl.load(TO + (bh * nchunks + cid) * K + s_lab64, mask=valid, other=0) + rank_in_chunk
        cnt = tl.load(CNT + bh * K + s_lab64, mask=valid, other=0)
        full = (cnt // BLOCK) * BLOCK
        is_rem = pos_in_c >= full
        dst = tl.where(
            is_rem,
            tl.load(RB + bh * K + s_lab64, mask=valid, other=0) + (pos_in_c - full),
            tl.load(CB + bh * K + s_lab64, mask=valid, other=0) + pos_in_c,
        )
        local_pos = r0 + s_idx.to(tl.int64)
        if HAS_IDX:
            val = tl.load(TOK_IDX + local_pos, mask=valid, other=0).to(tl.int32)
        else:
            val = local_pos.to(tl.int32) + pin_first
        tl.store(PERM + bh * tl.cast(L, tl.int64) + pin_first + dst.to(tl.int64), val, mask=valid)

    @triton.jit
    def _kmeans_means_from_aligned_perm_1d_kernel(
        X, PERM, CB, RB, CNT, OLD_C, NEW_C, L, K, H, pin_first, sx_b, sx_l, sx_h,
        D: tl.constexpr, BLOCK: tl.constexpr, T: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        b = bh // H
        h = bh % H
        n = tl.load(CNT + g)
        d = tl.arange(0, D).to(tl.int64)
        if n <= 0:
            tl.store(NEW_C + g * D + d, tl.load(OLD_C + g * D + d))
            return
        full = (n // BLOCK) * BLOCK
        rem = n - full
        base_x = X + b * tl.cast(sx_b, tl.int64) + h * tl.cast(sx_h, tl.int64)
        sxl64 = tl.cast(sx_l, tl.int64)
        base_p = PERM + bh * tl.cast(L, tl.int64) + pin_first
        acc = tl.zeros([D], dtype=tl.float32)
        if full > 0:
            c0 = tl.load(CB + g).to(tl.int64)
            for p in range(0, full, T):
                off = p + tl.arange(0, T)
                m = off < full
                tok = tl.load(base_p + c0 + off.to(tl.int64), mask=m, other=0).to(tl.int64)
                xv = tl.load(base_x + tok[:, None] * sxl64 + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
                acc += tl.sum(xv, axis=0)
        if rem > 0:
            r0 = tl.load(RB + g).to(tl.int64)
            for p in range(0, rem, T):
                off = p + tl.arange(0, T)
                m = off < rem
                tok = tl.load(base_p + r0 + off.to(tl.int64), mask=m, other=0).to(tl.int64)
                xv = tl.load(base_x + tok[:, None] * sxl64 + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
                acc += tl.sum(xv, axis=0)
        tl.store(NEW_C + g * D + d, (acc / n.to(tl.float32)).to(NEW_C.dtype.element_ty))


def compute_cov_metric(
    other: Tensor,
    *,
    mean_weight: float = 0.0,
    mean_cap: float = 20.0,
    stride: int = 8,
) -> Tensor:
    """Deterministic normalized `[B*H, D, D]` FP32 Mahalanobis metric `M` from `other [B, L, H, D]`.

    Uses exact centered FP32 Gram `bmm` (chunked over `BH` so peak transient memory stays `< 48 MiB` even at
    `L = 227K, H = 64`) with zero eigendecomposition and zero non-deterministic FP32 atomics (`self_rel_l2 == 0.0`).
    """
    if stride < 1:
        raise Refused(f"compute_cov_metric: stride must be >= 1, got {stride}")
    if mean_weight < 0.0 or mean_cap < 0.0:
        raise Refused(f"compute_cov_metric: mean_weight ({mean_weight}) and mean_cap ({mean_cap}) must be >= 0")
    if other.ndim != 4:
        raise Refused(f"compute_cov_metric: expected 4D [B, L, H, D], got {tuple(other.shape)}")
    B, L, H, D = other.shape
    if L <= 0:
        raise Refused("compute_cov_metric: L must be >= 1")
    BH = B * H
    xs = other[:, ::stride].transpose(1, 2).reshape(BH, -1, D)
    Ls = xs.shape[1]
    out = torch.empty((BH, D, D), dtype=torch.float32, device=other.device)
    head_chunk = max(1, min(BH, max(1, 524288 // max(Ls, 1))))

    with torch.amp.autocast(device_type=other.device.type, enabled=False):
        for h0 in range(0, BH, head_chunk):
            h1 = min(BH, h0 + head_chunk)
            ch_n = h1 - h0
            xf = xs[h0:h1].float()
            mu = xf.mean(dim=1)  # [ch_n, D]
            xc = xf - mu.unsqueeze(1)
            cov = torch.bmm(xc.transpose(1, 2), xc) * (1.0 / float(Ls))
            cov = 0.5 * (cov + cov.transpose(1, 2))
            avg_eig = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-8)
            cov_n = cov / avg_eig.view(ch_n, 1, 1)
            if mean_weight != 0.0 and mean_cap != 0.0:
                mu_sq = mu.square().sum(dim=-1).clamp_min(1e-12)
                w = (float(mean_weight) * (mu_sq / avg_eig)).clamp(max=float(mean_cap))
                u = mu / mu_sq.sqrt().unsqueeze(-1)
                cov_n = cov_n + w.view(ch_n, 1, 1) * (u.unsqueeze(2) * u.unsqueeze(1))
            out[h0:h1].copy_(cov_n)
    return out


def _segment_means_torch(x_bh_ld: Tensor, K: int) -> Tensor:
    """Deterministic equal-run segment means of `[BH, L, D]` -> `[BH, K, D]` matching `_strided_segment_means_1d_kernel`."""
    BH, L, D = x_bh_ld.shape
    run = max(1, L // K)
    trimmed = x_bh_ld[:, : K * run, :].reshape(BH, K, run, D)
    return trimmed.float().mean(dim=2).to(x_bh_ld.dtype).contiguous()


def _assign_mahal(
    x: Tensor,
    c: Tensor,
    M: Tensor,
    labels: Tensor,
    *,
    pin_first: int = 0,
    tok_idx: Optional[Tensor] = None,
    precomp: Optional[tuple[Tensor, Tensor]] = None,
) -> None:
    """Mahalanobis nearest-centroid assign: `argmin_k c_k^T M c_k + x^T (-2 M c_k)`."""
    B, L_x, H, D = x.shape
    L = int(tok_idx.numel()) if tok_idx is not None else (L_x - pin_first)
    BH = B * H
    K = c.shape[1]
    is_pow2_d = D > 0 and (D & (D - 1)) == 0
    if _gpu_triton(x) and is_pow2_d and 32 <= D <= 256 and K <= 2048 and x.stride(-1) == 1 and L > 0:
        if precomp is not None and precomp[0].dtype == x.dtype:
            c2, csq = precomp
        else:
            c2 = torch.empty((BH, K, D), dtype=x.dtype, device=x.device)
            csq = torch.empty((BH, K), dtype=torch.float32, device=x.device)
            nt_k = triton.cdiv(K, 64)
            _mahal_c2_csq_1d_kernel[(BH * nt_k,)](
                c.contiguous(), M.contiguous(), c2, csq, nt_k, K=K, D=D, BM=64, num_warps=4, num_stages=2
            )
        bn = 128 if (D == 128 and L >= 256) else 64
        nt_l = triton.cdiv(L, bn)
        bk = 64 if K >= 64 else 32
        dummy_idx = labels if tok_idx is None else tok_idx.contiguous()
        _assign_mahal_1d_kernel[(BH * nt_l,)](
            x, dummy_idx, c2, csq, labels,
            L, K, H, pin_first, nt_l,
            x.stride(0), x.stride(1), x.stride(2),
            HAS_IDX=(tok_idx is not None), D=D, BN=bn, BK=bk,
            num_warps=(8 if bn == 128 else 4), num_stages=2,
        )
        return

    x_use = x[:, tok_idx.long()] if tok_idx is not None else x[:, pin_first:]
    cf = c.float()
    Mc = torch.bmm(cf, M.float())
    csq = (cf * Mc).sum(dim=-1)  # [BH, K]
    c2_f = -2.0 * Mc             # [BH, K, D]
    xf = x_use.transpose(1, 2).reshape(BH, L, D).float()
    chunk = 2048
    for s0 in range(0, L, chunk):
        s1 = min(L, s0 + chunk)
        sc = csq.unsqueeze(1) + torch.bmm(xf[:, s0:s1, :], c2_f.transpose(1, 2))
        labels[:, s0:s1].copy_(sc.argmin(dim=-1).to(torch.int32))


def _kmeans_means_fast_gpu(
    x: Tensor,
    labels: Tensor,
    old_c: Tensor,
    K: int,
    BH: int,
    H: int,
    D: int,
    scratch: Optional[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = None,
) -> Tensor:
    """100% deterministic zero-atomic Triton cluster centroid update with optional scratch reuse."""
    _, L, _, _ = x.shape
    dev = x.device
    CHUNK = 512
    SHIFT = 9
    BK_p = triton.next_power_of_2(K)
    nchunks = triton.cdiv(L, CHUNK)
    if scratch is not None and scratch[0].shape == (BH, nchunks, K) and scratch[3].shape == (BH, L):
        tc, cnt, cb, order, out = scratch
    else:
        tc = torch.empty((BH, nchunks, K), dtype=torch.int32, device=dev)
        cnt = torch.empty((BH, K), dtype=torch.int32, device=dev)
        cb = torch.empty((BH, K), dtype=torch.int32, device=dev)
        order = torch.empty((BH, L), dtype=torch.int32, device=dev)
        out = torch.empty_like(old_c)
    _single_hist_1d_kernel[(BH * nchunks,)](labels, tc, L, nchunks, K=K, BK=BK_p, CHUNK=CHUNK, num_warps=2)
    _single_scan_flat_inplace_1d_kernel[(BH,)](tc, cnt, cb, nchunks, K=K, BK=BK_p, num_warps=4)
    _single_bitonic_flat_scatter_1d_kernel[(BH * nchunks,)](
        labels, tc, cb, order, L, nchunks, K=K, CHUNK=CHUNK, SHIFT=SHIFT, num_warps=8
    )
    _kmeans_means_from_order_1d_kernel[(BH * K,)](
        x, order, cb, cnt, old_c, out, L, K, H, x.stride(0), x.stride(1), x.stride(2), D=D, T=64, num_warps=4
    )
    return out if scratch is None else out.clone()


def _tour_order_mahal_gpu(c: Tensor, M: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    BH, K, D = c.shape
    dev = c.device
    c_c = c.contiguous()
    c_bf = c_c.to(torch.bfloat16) if c_c.dtype != torch.bfloat16 else c_c
    c2 = torch.empty((BH, K, D), dtype=c_c.dtype, device=dev)
    csq = torch.empty((BH, K), dtype=torch.float32, device=dev)
    nt_k = triton.cdiv(K, 64)
    _mahal_c2_csq_1d_kernel[(BH * nt_k,)](
        c_c, M.float().contiguous(), c2, csq, nt_k, K=K, D=D, BM=64, num_warps=4, num_stages=2
    )
    neg2dot = torch.bmm(c_bf, c2.to(torch.bfloat16).transpose(1, 2)).contiguous()
    order = torch.empty((BH, K), dtype=torch.int32, device=dev)
    bk = triton.next_power_of_2(K)
    _greedy_tsp_from_dot_1d_kernel[(BH,)](
        neg2dot, csq, order, K=K, BK=bk, num_warps=1 if bk <= 256 else 4
    )
    out = torch.empty_like(c_c)
    c2_ord = torch.empty_like(c2)
    csq_ord = torch.empty_like(csq)
    _gather_centroids3_1d_kernel[(BH * K,)](c_c, c2, csq, order, out, c2_ord, csq_ord, K, D=D, num_warps=2)
    return out, c2_ord, csq_ord


def tour_order_centroids_mahal(c: Tensor, M: Tensor) -> Tensor:
    """Greedy nearest-neighbor TSP tour ordering of `c [BH, K, D]` under Mahalanobis metric `M [BH, D, D]`."""
    BH, K, D = c.shape
    if K <= 2:
        return c.contiguous()
    if _gpu_triton(c) and 32 <= D <= 256 and (D & (D - 1)) == 0 and K <= 2048:
        out, _, _ = _tour_order_mahal_gpu(c, M)
        return out
    cf = c.float()
    Mf = M.float()
    Mc = torch.bmm(cf, Mf)
    sq = (cf * Mc).sum(dim=-1)
    dot = torch.bmm(cf, Mc.transpose(1, 2))
    d2 = (sq.unsqueeze(2) + sq.unsqueeze(1) - 2.0 * dot).clamp_min(0.0)
    dc = cf - cf.mean(dim=1, keepdim=True)
    start = (dc * torch.bmm(dc, Mf)).sum(dim=-1).argmax(dim=-1)
    visited = torch.zeros((BH, K), dtype=torch.bool, device=c.device)
    order = torch.empty((BH, K), dtype=torch.long, device=c.device)
    curr = start.long()
    bh_idx = torch.arange(BH, device=c.device)
    for step in range(K):
        visited[bh_idx, curr] = True
        order[bh_idx, step] = curr
        if step < K - 1:
            curr = d2[bh_idx, curr].masked_fill(visited, float("inf")).argmin(dim=-1)
    return torch.gather(c, 1, order.unsqueeze(-1).expand(BH, K, D)).contiguous()


def _kmeans_means_torch(x_bh_ld: Tensor, labels: Tensor, old_c: Tensor, K: int) -> tuple[Tensor, Tensor]:
    """100% deterministic cluster centroid update `[BH, L, D]` -> `(new_c [BH, K, D], shift [BH])` (ZERO float atomics)."""
    BH, L, D = x_bh_ld.shape
    if _gpu_triton(x_bh_ld) and 32 <= D <= 256 and (D & (D - 1)) == 0 and K <= 2048:
        x4 = x_bh_ld.contiguous().view(1, BH, L, D).transpose(1, 2).contiguous()
        new_c = _kmeans_means_fast_gpu(x4, labels.to(torch.int32).contiguous(), old_c, K, BH, BH, D)
        shift = (new_c.float() - old_c.float()).norm(dim=-1).amax(dim=-1)
        return new_c, shift
    dev = x_bh_ld.device
    lab_l = labels.long().clamp(0, K - 1)
    order = torch.argsort(lab_l, dim=-1, stable=True)
    lab_s = torch.gather(lab_l, 1, order)
    x_s = torch.gather(x_bh_ld.float(), 1, order.unsqueeze(-1).expand(BH, L, D))
    prefix = torch.zeros((BH, L + 1, D), dtype=torch.float64, device=dev)
    prefix[:, 1:, :] = x_s.double().cumsum(dim=1)
    k_grid = torch.arange(K, device=dev, dtype=torch.long).unsqueeze(0).expand(BH, K)
    starts = torch.searchsorted(lab_s, k_grid, side="left")
    ends = torch.searchsorted(lab_s, k_grid, side="right")
    cnt = (ends - starts).to(torch.float64)
    sum_k = torch.gather(prefix, 1, ends.unsqueeze(-1).expand(BH, K, D)) - torch.gather(
        prefix, 1, starts.unsqueeze(-1).expand(BH, K, D)
    )
    has_pts = cnt > 0.5
    mean_f = torch.where(has_pts.unsqueeze(-1), (sum_k / cnt.clamp_min(1.0).unsqueeze(-1)).float(), old_c.float())
    shift = (mean_f - old_c.float()).norm(dim=-1).amax(dim=-1)
    return mean_f.to(old_c.dtype).contiguous(), shift


def cov_aligned_kmeans(
    x: Tensor,
    K: int,
    iters: int,
    centroids: Optional[Tensor] = None,
    *,
    M: Tensor,
    block: int = 128,
    pin_first: int = 128,
    pin_idx: Optional[Tensor] = None,
    align: bool = True,
    init_stride: int = 4,
    tour: bool | str = True,
    tok_idx: Optional[Tensor] = None,
    update_centroids: bool = True,
    warm_sub_iters: int = 0,
) -> tuple[SideLayout, Tensor]:
    """Full-covariance Mahalanobis block-aligned k-means returning `(SideLayout, centroids)`.

    Supports both:
      - Prefix pinning (`pin_first >= 0` with `tok_idx=None`), OR
      - Explicit subset clustering (`tok_idx` 1D `int32` video indices + optional `pin_idx` 1D `int32` non-video
        prefix indices placed at `0 .. len(pin_idx) - 1` so `perm` has total length `len(pin_idx) + len(tok_idx)`!).
    """
    if x.ndim != 4:
        raise Refused(f"cov_aligned_kmeans: expected 4D [B, L, H, D], got {tuple(x.shape)}")
    B, L_x, H, D = x.shape
    BH = B * H
    if iters < 1:
        raise Refused(f"cov_aligned_kmeans: iters must be >= 1, got {iters}")
    if warm_sub_iters < 0:
        raise Refused(f"cov_aligned_kmeans: warm_sub_iters must be >= 0, got {warm_sub_iters}")
    if init_stride < 1:
        raise Refused(f"cov_aligned_kmeans: init_stride must be >= 1, got {init_stride}")

    pin_idx_c: Optional[Tensor] = None
    if tok_idx is not None:
        idx_c = tok_idx.to(device=x.device, dtype=torch.int32).contiguous()
        Lv = int(idx_c.numel())
        if pin_idx is not None:
            pin_idx_c = pin_idx.to(device=x.device, dtype=torch.int32).contiguous()
            eff_pin = int(pin_idx_c.numel())
        else:
            if pin_first != 0:
                raise Refused(f"cov_aligned_kmeans: tok_idx without pin_idx requires pin_first == 0, got {pin_first}")
            eff_pin = 0
        L_out = eff_pin + Lv
    else:
        if pin_first < 0 or pin_first >= L_x:
            raise Refused(f"cov_aligned_kmeans: pin_first={pin_first} out of [0, {L_x})")
        eff_pin = int(pin_first)
        Lv = L_x - eff_pin
        L_out = L_x
        idx_c = None

    if K < 1 or K > Lv:
        raise Refused(f"cov_aligned_kmeans: K={K} out of [1, {Lv}]")
    Mf = M.float().reshape(BH, D, D).contiguous()

    if _gpu_triton(x) and 32 <= D <= 256 and (D & (D - 1)) == 0 and K <= 2048 and x.stride(-1) == 1:
        dev = x.device
        CHUNK = 512
        SHIFT = 9
        BK_p = triton.next_power_of_2(K)
        full_iters = iters
        if centroids is None:
            if init_stride > 1 and (Lv // init_stride) >= K:
                x_sub = (
                    x[:, idx_c[::init_stride].long()].contiguous()
                    if idx_c is not None
                    else x[:, eff_pin:][:, ::init_stride]
                )
                Ls = x_sub.shape[1]
                c = torch.empty((BH, K, D), dtype=x.dtype, device=dev)
                _strided_segment_means_1d_kernel[(BH * K,)](
                    x_sub, c, K, Ls // K, H, x_sub.stride(0), x_sub.stride(1), x_sub.stride(2), D=D, T=32, num_warps=4
                )
                labels_s = torch.empty((BH, Ls), dtype=torch.int32, device=dev)
                nchunks_s = triton.cdiv(Ls, CHUNK)
                km_scratch_s = (
                    torch.empty((BH, nchunks_s, K), dtype=torch.int32, device=dev),
                    torch.empty((BH, K), dtype=torch.int32, device=dev),
                    torch.empty((BH, K), dtype=torch.int32, device=dev),
                    torch.empty((BH, Ls), dtype=torch.int32, device=dev),
                    torch.empty_like(c),
                )
                for _ in range(iters):
                    _assign_mahal(x_sub, c, Mf, labels_s)
                    c_next = _kmeans_means_fast_gpu(x_sub, labels_s, c, K, BH, H, D, scratch=km_scratch_s)
                    c = c_next
                del km_scratch_s
                full_iters = 1
            else:
                x_init = x[:, idx_c.long()].contiguous() if idx_c is not None else x[:, eff_pin:]
                c = torch.empty((BH, K, D), dtype=x.dtype, device=dev)
                _strided_segment_means_1d_kernel[(BH * K,)](
                    x_init, c, K, Lv // K, H, x_init.stride(0), x_init.stride(1), x_init.stride(2), D=D, T=32, num_warps=4
                )
        else:
            c = centroids.reshape(BH, K, D).contiguous()
            if warm_sub_iters > 0 and update_centroids and (Lv // init_stride) >= K:
                x_sub = (
                    x[:, idx_c[::init_stride].long()].contiguous()
                    if idx_c is not None
                    else x[:, eff_pin:][:, ::init_stride]
                )
                Ls = x_sub.shape[1]
                labels_s = torch.empty((BH, Ls), dtype=torch.int32, device=dev)
                for _ in range(warm_sub_iters):
                    _assign_mahal(x_sub, c, Mf, labels_s)
                    c = _kmeans_means_fast_gpu(x_sub, labels_s, c, K, BH, H, D)

        precomp_assign: Optional[tuple[Tensor, Tensor]] = None
        if tour is True or (tour == "init" and centroids is None):
            if K > 2:
                c, c2_ord, csq_ord = _tour_order_mahal_gpu(c, Mf)
                precomp_assign = (c2_ord, csq_ord)

        labels = torch.empty((BH, Lv), dtype=torch.int32, device=dev)
        for _ in range(full_iters - 1):
            _assign_mahal(x, c, Mf, labels, pin_first=eff_pin, tok_idx=idx_c, precomp=precomp_assign)
            precomp_assign = None
            x_part = x[:, idx_c.long()].contiguous() if idx_c is not None else x[:, eff_pin:]
            c = _kmeans_means_fast_gpu(x_part, labels, c, K, BH, H, D)
        _assign_mahal(x, c, Mf, labels, pin_first=eff_pin, tok_idx=idx_c, precomp=precomp_assign)

        offs_side = fixed_side_offsets(L_out, block, dev)
        nchunks = triton.cdiv(Lv, CHUNK)
        tc = torch.empty((BH, nchunks, K), dtype=torch.int32, device=dev)
        to = torch.empty_like(tc)
        cnt = torch.empty((BH, K), dtype=torch.int32, device=dev)
        cb = torch.empty((BH, K), dtype=torch.int32, device=dev)
        rb = torch.empty((BH, K), dtype=torch.int32, device=dev)
        perm = torch.empty((B, H, L_out), dtype=torch.int32, device=dev)
        eff_blk = block if align else 1
        _single_hist_1d_kernel[(BH * nchunks,)](labels, tc, Lv, nchunks, K=K, BK=BK_p, CHUNK=CHUNK, num_warps=2)
        pin_arg = pin_idx_c if pin_idx_c is not None else perm
        _single_scan_align_1d_kernel[(BH,)](
            tc, to, cnt, cb, rb, perm, pin_arg, L_out, eff_pin, nchunks,
            HAS_PIN_IDX=(pin_idx_c is not None), K=K, BK=BK_p, BLOCK=eff_blk, P_CHUNK=128, num_warps=4,
        )
        idx_arg = idx_c if idx_c is not None else perm
        _single_bitonic_scatter_1d_kernel[(BH * nchunks,)](
            labels, to, cnt, cb, rb, perm, idx_arg, Lv, L_out, eff_pin, nchunks,
            K=K, CHUNK=CHUNK, SHIFT=SHIFT, BLOCK=eff_blk, HAS_IDX=(idx_c is not None), num_warps=8,
        )
        if not update_centroids and centroids is not None and full_iters == 1:
            return SideLayout(perm=perm, offsets=offs_side, block=block), c
        c_new = torch.empty_like(c)
        _kmeans_means_from_aligned_perm_1d_kernel[(BH * K,)](
            x, perm, cb, rb, cnt, c, c_new, L_out, K, H, eff_pin,
            x.stride(0), x.stride(1), x.stride(2),
            D=D, BLOCK=eff_blk, T=64, num_warps=4,
        )
        return SideLayout(perm=perm, offsets=offs_side, block=block), c_new

    # Exact deterministic PyTorch CPU / fallback path
    x_vid = x[:, idx_c.long()].contiguous() if idx_c is not None else x[:, eff_pin:].contiguous()
    x_vid_bh = x_vid.transpose(1, 2).reshape(BH, Lv, D)
    full_iters = iters

    if centroids is None:
        if init_stride > 1 and (Lv // init_stride) >= K:
            x_sub = x_vid[:, ::init_stride].contiguous()
            x_sub_bh = x_sub.transpose(1, 2).reshape(BH, -1, D)
            Ls = x_sub_bh.shape[1]
            c = _segment_means_torch(x_sub_bh, K)
            labels_s = torch.empty((BH, Ls), dtype=torch.int32, device=x.device)
            for _ in range(iters):
                _assign_mahal(x_sub, c, Mf, labels_s)
                c, shift = _kmeans_means_torch(x_sub_bh, labels_s, c, K)
                if float(shift.amax().item()) < _KMEANS_TOL:
                    break
            full_iters = 1
        else:
            c = _segment_means_torch(x_vid_bh, K)
    else:
        c = centroids.reshape(BH, K, D).contiguous()
        if warm_sub_iters > 0 and update_centroids and (Lv // init_stride) >= K:
            x_sub = x_vid[:, ::init_stride].contiguous()
            x_sub_bh = x_sub.transpose(1, 2).reshape(BH, -1, D)
            Ls = x_sub_bh.shape[1]
            labels_s = torch.empty((BH, Ls), dtype=torch.int32, device=x.device)
            for _ in range(warm_sub_iters):
                _assign_mahal(x_sub, c, Mf, labels_s)
                c, shift = _kmeans_means_torch(x_sub_bh, labels_s, c, K)
                if float(shift.amax().item()) < _KMEANS_TOL:
                    break

    if tour is True or (tour == "init" and centroids is None):
        c = tour_order_centroids_mahal(c, Mf)

    labels = torch.empty((BH, Lv), dtype=torch.int32, device=x.device)
    for it in range(full_iters):
        _assign_mahal(x_vid, c, Mf, labels)
        if update_centroids or centroids is None or it < full_iters - 1:
            c, shift = _kmeans_means_torch(x_vid_bh, labels, c, K)
            if it < full_iters - 1 and float(shift.amax().item()) < _KMEANS_TOL:
                break

    # Stable block-aligned packing (core full blocks first, then packed remainders)
    perm_raw = torch.argsort(labels, dim=-1, stable=True).to(torch.int32)  # [BH, Lv]
    if align:
        lab_s = torch.gather(labels, 1, perm_raw.long())  # [BH, Lv] sorted cluster ids
        cnts = torch.zeros((BH, K), dtype=torch.int32, device=x.device)
        cnts.scatter_add_(1, lab_s.long(), torch.ones_like(lab_s, dtype=torch.int32))
        starts = cnts.cumsum(dim=-1, dtype=torch.int32) - cnts
        full_sizes = (cnts // block) * block
        tok_start = torch.gather(starts, 1, lab_s.long())
        tok_full = torch.gather(full_sizes, 1, lab_s.long())
        pos_in_c = torch.arange(Lv, device=x.device, dtype=torch.int32).unsqueeze(0) - tok_start
        is_rem = pos_in_c >= tok_full
        sort_key = is_rem.to(torch.int32) * K + lab_s
        order = torch.argsort(sort_key, dim=-1, stable=True)
        perm_local = torch.gather(perm_raw, 1, order).view(B, H, Lv)
    else:
        perm_local = perm_raw.view(B, H, Lv)

    if idx_c is not None:
        perm_v = idx_c[perm_local.long()].to(torch.int32).contiguous()
    else:
        perm_v = (perm_local + eff_pin).contiguous()

    if eff_pin > 0:
        if pin_idx_c is not None:
            prefix = pin_idx_c.view(1, 1, eff_pin).expand(B, H, eff_pin)
        else:
            prefix = torch.arange(eff_pin, device=x.device, dtype=torch.int32).view(1, 1, eff_pin).expand(B, H, eff_pin)
        perm = torch.cat([prefix, perm_v], dim=-1).contiguous()
    else:
        perm = perm_v

    return SideLayout(perm=perm, offsets=fixed_side_offsets(L_out, block, x.device), block=block), c


# ===========================================================================
# 3. L1 2-Prototype FP8 Sub-Q & Zero-Sync Floored Cross-Head KKT Selection
# ===========================================================================


def pack_q_pair_16(q_lo: Tensor, q_hi: Tensor) -> Tensor:
    """Pack `(q_lo, q_hi) [B, H, nq, D]` into 16-row interleaved `[B, H, ceil(nq/8)*16, D]` layout."""
    B, H, nq, D = q_lo.shape
    n8 = (nq + 7) // 8
    pad = n8 * 8 - nq
    if pad > 0:
        q_lo = F.pad(q_lo, (0, 0, 0, pad), value=0.0)
        q_hi = F.pad(q_hi, (0, 0, 0, pad), value=0.0)
    lo8 = q_lo.view(B, H, n8, 8, D)
    hi8 = q_hi.view(B, H, n8, 8, D)
    return torch.cat([lo8, hi8], dim=3).reshape(B, H, n8 * 16, D).contiguous()


if HAS_TRITON:

    @triton.jit
    def _q_aligned_perm_mean_ex2_1d_kernel(
        Q_ptr, PERM_ptr, QP_ptr, QM_ptr, QEX2_ptr, U0_ptr, QLO_ptr, QHI_ptr, QPAIR_ptr,
        L_pad, nq, H, scale,
        sq_b, sq_l, sq_h,
        sp_b, sp_h,
        sqp_b, sqp_l, sqp_h,
        sqm_b, sqm_h, sqm_n,
        sqh_b, sqh_h, sqh_n,
        sqpr_b, sqpr_h, sqpr_n,
        WRITE_TOUR_HALVES: tl.constexpr,
        BLOCK: tl.constexpr, SUB: tl.constexpr, D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // nq
        blk64 = pid % nq
        b = bh // H
        h = bh % H
        base_r = blk64 * BLOCK
        rd = tl.arange(0, D).to(tl.int64)
        acc = tl.zeros([D], dtype=tl.float32)
        acc2 = tl.zeros([D], dtype=tl.float32)
        acc_lo = tl.zeros([D], dtype=tl.float32)
        acc_hi = tl.zeros([D], dtype=tl.float32)
        cnt = tl.zeros([], dtype=tl.int32)
        cnt_lo = tl.zeros([], dtype=tl.int32)
        cnt_hi = tl.zeros([], dtype=tl.int32)

        sqb64, sql64, sqh64 = tl.cast(sq_b, tl.int64), tl.cast(sq_l, tl.int64), tl.cast(sq_h, tl.int64)
        sqpb64, sqpl64, sqph64 = tl.cast(sqp_b, tl.int64), tl.cast(sqp_l, tl.int64), tl.cast(sqp_h, tl.int64)
        spb64, sph64 = tl.cast(sp_b, tl.int64), tl.cast(sp_h, tl.int64)

        for off in tl.static_range(0, BLOCK, SUB):
            r = base_r + off + tl.arange(0, SUB).to(tl.int64)
            in_b = r < L_pad
            src = tl.load(PERM_ptr + b * spb64 + h * sph64 + r, mask=in_b, other=-1)
            valid = in_b & (src >= 0)
            src64 = tl.where(valid, src, 0).to(tl.int64)
            x = tl.load(
                Q_ptr + b * sqb64 + src64[:, None] * sql64 + h * sqh64 + rd[None, :],
                mask=valid[:, None], other=0.0,
            )
            tl.store(
                QP_ptr + b * sqpb64 + r[:, None] * sqpl64 + h * sqph64 + rd[None, :],
                x, mask=in_b[:, None],
            )
            xf = x.to(tl.float32)
            acc += tl.sum(xf, axis=0)
            acc2 += tl.sum(xf * xf, axis=0)
            c_sub = tl.sum(valid.to(tl.int32), axis=0)
            cnt += c_sub
            if off < (BLOCK // 2):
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
        m_off = b * tl.cast(sqm_b, tl.int64) + h * tl.cast(sqm_h, tl.int64) + blk64 * tl.cast(sqm_n, tl.int64) + rd
        tl.store(QM_ptr + m_off, mu)
        tl.store(QEX2_ptr + m_off, ex2)
        if WRITE_TOUR_HALVES:
            h_off = b * tl.cast(sqh_b, tl.int64) + h * tl.cast(sqh_h, tl.int64) + blk64 * tl.cast(sqh_n, tl.int64) + rd
            tl.store(QLO_ptr + h_off, qlo.to(QLO_ptr.dtype.element_ty))
            tl.store(QHI_ptr + h_off, qhi.to(QHI_ptr.dtype.element_ty))
            row_lo = ((blk64 // 8) * 16) + (blk64 & 7)
            row_hi = row_lo + 8
            pr_base = b * tl.cast(sqpr_b, tl.int64) + h * tl.cast(sqpr_h, tl.int64) + rd
            sqprn64 = tl.cast(sqpr_n, tl.int64)
            tl.store(QPAIR_ptr + pr_base + row_lo * sqprn64, (qlo * scale).to(QPAIR_ptr.dtype.element_ty))
            tl.store(QPAIR_ptr + pr_base + row_hi * sqprn64, (qhi * scale).to(QPAIR_ptr.dtype.element_ty))
        else:
            u0 = qlo - qhi
            unorm = tl.sqrt(tl.sum(u0 * u0, axis=0)) + 1e-8
            tl.store(U0_ptr + m_off, u0 * (1.0 / unorm))

    @triton.jit
    def _q_pc_two_halves_1d_kernel(
        QP_ptr, VALID_ptr, QM_ptr, U0_ptr, QLO_ptr, QHI_ptr, QPAIR_ptr,
        L_pad, nq, H, scale,
        sqp_b, sqp_l, sqp_h,
        sqm_b, sqm_h, sqm_n,
        sqh_b, sqh_h, sqh_n,
        sqpr_b, sqpr_h, sqpr_n,
        PC_ITERS: tl.constexpr, BLOCK: tl.constexpr, SUB: tl.constexpr, D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // nq
        blk64 = pid % nq
        b = bh // H
        h = bh % H
        base_r = blk64 * BLOCK
        rd = tl.arange(0, D).to(tl.int64)
        m_off = b * tl.cast(sqm_b, tl.int64) + h * tl.cast(sqm_h, tl.int64) + blk64 * tl.cast(sqm_n, tl.int64) + rd
        mu = tl.load(QM_ptr + m_off).to(tl.float32)
        u = tl.load(U0_ptr + m_off).to(tl.float32)
        sqpb64, sqpl64, sqph64 = tl.cast(sqp_b, tl.int64), tl.cast(sqp_l, tl.int64), tl.cast(sqp_h, tl.int64)

        for _it in tl.static_range(0, PC_ITERS):
            unew = tl.zeros([D], dtype=tl.float32)
            for off in tl.static_range(0, BLOCK, SUB):
                r = base_r + off + tl.arange(0, SUB).to(tl.int64)
                valid = (r < L_pad) & (tl.load(VALID_ptr + r, mask=(r < L_pad), other=0) != 0)
                x = tl.load(
                    QP_ptr + b * sqpb64 + r[:, None] * sqpl64 + h * sqph64 + rd[None, :],
                    mask=valid[:, None], other=0.0,
                ).to(tl.float32)
                dq = tl.where(valid[:, None], x - mu[None, :], 0.0)
                proj = tl.sum(dq * u[None, :], axis=1)
                unew += tl.sum(dq * proj[:, None], axis=0)
            unorm = tl.sqrt(tl.sum(unew * unew, axis=0))
            u = tl.where(unorm > 1e-8, unew * (1.0 / tl.maximum(unorm, 1e-8)), u)

        sum_hi = tl.zeros([D], dtype=tl.float32)
        sum_lo = tl.zeros([D], dtype=tl.float32)
        cnt_hi = tl.zeros([], dtype=tl.int32)
        cnt_lo = tl.zeros([], dtype=tl.int32)
        for off in tl.static_range(0, BLOCK, SUB):
            r = base_r + off + tl.arange(0, SUB).to(tl.int64)
            valid = (r < L_pad) & (tl.load(VALID_ptr + r, mask=(r < L_pad), other=0) != 0)
            x = tl.load(
                QP_ptr + b * sqpb64 + r[:, None] * sqpl64 + h * sqph64 + rd[None, :],
                mask=valid[:, None], other=0.0,
            ).to(tl.float32)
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
        h_off = b * tl.cast(sqh_b, tl.int64) + h * tl.cast(sqh_h, tl.int64) + blk64 * tl.cast(sqh_n, tl.int64) + rd
        tl.store(QLO_ptr + h_off, qlo.to(QLO_ptr.dtype.element_ty))
        tl.store(QHI_ptr + h_off, qhi.to(QHI_ptr.dtype.element_ty))
        row_lo = ((blk64 // 8) * 16) + (blk64 & 7)
        row_hi = row_lo + 8
        pr_base = b * tl.cast(sqpr_b, tl.int64) + h * tl.cast(sqpr_h, tl.int64) + rd
        sqprn64 = tl.cast(sqpr_n, tl.int64)
        tl.store(QPAIR_ptr + pr_base + row_lo * sqprn64, (qlo * scale).to(QPAIR_ptr.dtype.element_ty))
        tl.store(QPAIR_ptr + pr_base + row_hi * sqprn64, (qhi * scale).to(QPAIR_ptr.dtype.element_ty))


def query_prototypes(
    q: Tensor,
    perm_pad: Tensor,
    valid_q: Tensor,
    scale: float,
    *,
    compute_subq: bool = True,
    subq_mode: str = "pc",
    pc_iters: int = 1,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Permute `q [B, Lq, H, D]` into 128-aligned `qp [B, L_pad, H, D]` and compute `(qm, qex2, q_lo, q_hi, q_pair)`."""
    B, _, H, D = q.shape
    L_pad = perm_pad.shape[-1]
    if (
        perm_pad.shape != (B, H, L_pad)
        or L_pad % 128 != 0
        or valid_q.shape != (L_pad,)
        or perm_pad.dtype not in (torch.int32, torch.int64)
        or valid_q.dtype != torch.bool
        or perm_pad.device != q.device
        or valid_q.device != q.device
    ):
        raise Refused("query_prototypes: expected 128-aligned [B,H,Lpad] indices and bool [Lpad] validity on Q device")
    if subq_mode not in ("pc", "tour_half") or pc_iters < 0:
        raise Refused(f"query_prototypes: unknown subq_mode={subq_mode!r} or pc_iters={pc_iters}")
    nq = L_pad // 128
    nq_pair = ((nq + 7) // 8) * 16
    dev = q.device
    qp = torch.empty((B, L_pad, H, D), dtype=q.dtype, device=dev)
    qm = torch.empty((B, H, nq, D), dtype=torch.float32, device=dev)
    qex2 = torch.empty((B, H, nq, D), dtype=torch.float32, device=dev)
    use_tour = compute_subq and (subq_mode == "tour_half")

    if _gpu_triton(q) and q.stride(-1) == 1 and (D & (D - 1)) == 0 and L_pad > 0:
        pc = perm_pad.contiguous()
        q_lo = torch.empty((B, H, nq, D), dtype=q.dtype, device=dev) if compute_subq else qm
        q_hi = torch.empty((B, H, nq, D), dtype=q.dtype, device=dev) if compute_subq else qm
        q_pair = torch.zeros((B, H, nq_pair, D), dtype=q.dtype, device=dev) if compute_subq else qm
        u0 = qm if use_tour else torch.empty((B, H, nq, D), dtype=torch.float32, device=dev)
        _q_aligned_perm_mean_ex2_1d_kernel[(B * H * nq,)](
            q, pc, qp, qm, qex2, u0, q_lo, q_hi, q_pair,
            L_pad, nq, H, float(scale),
            q.stride(0), q.stride(1), q.stride(2),
            pc.stride(0), pc.stride(1),
            qp.stride(0), qp.stride(1), qp.stride(2),
            qm.stride(0), qm.stride(1), qm.stride(2),
            q_lo.stride(0) if compute_subq else 0, q_lo.stride(1) if compute_subq else 0, q_lo.stride(2) if compute_subq else 0,
            q_pair.stride(0) if compute_subq else 0, q_pair.stride(1) if compute_subq else 0, q_pair.stride(2) if compute_subq else 0,
            WRITE_TOUR_HALVES=use_tour, BLOCK=128, SUB=32, D=D, num_warps=4,
        )
        if compute_subq and not use_tour:
            vq_u8 = valid_q.to(torch.uint8).contiguous()
            _q_pc_two_halves_1d_kernel[(B * H * nq,)](
                qp, vq_u8, qm, u0, q_lo, q_hi, q_pair,
                L_pad, nq, H, float(scale),
                qp.stride(0), qp.stride(1), qp.stride(2),
                qm.stride(0), qm.stride(1), qm.stride(2),
                q_lo.stride(0), q_lo.stride(1), q_lo.stride(2),
                q_pair.stride(0), q_pair.stride(1), q_pair.stride(2),
                PC_ITERS=int(pc_iters), BLOCK=128, SUB=32, D=D, num_warps=4,
            )
        elif not compute_subq:
            q_lo = qm.to(q.dtype).contiguous()
            q_hi = q_lo
            q_pair = pack_q_pair_16((qm * float(scale)).to(q.dtype), (qm * float(scale)).to(q.dtype))
        return qp, qm, qex2, q_lo, q_hi, q_pair

    # Exact PyTorch CPU / fallback
    valid_m = (perm_pad >= 0) & valid_q.view(1, 1, L_pad)
    src_safe = perm_pad.clamp(min=0).long().unsqueeze(-1).expand(B, H, L_pad, D)
    gathered = torch.gather(q.transpose(1, 2), 2, src_safe)
    gathered = torch.where(valid_m.unsqueeze(-1), gathered, torch.zeros_like(gathered))
    qp.copy_(gathered.transpose(1, 2))
    qf = gathered.float().view(B, H, nq, 128, D)
    qv = valid_m.view(B, H, nq, 128, 1).float()
    cnt = qv.sum(dim=3, keepdim=True).clamp(min=1.0)
    mu = qf.sum(dim=3, keepdim=True) / cnt
    qm.copy_(mu.squeeze(3))
    qex2.copy_(qf.square().sum(dim=3) / cnt.squeeze(3))
    if not compute_subq:
        ql = qm.to(q.dtype).contiguous()
        q_pair = pack_q_pair_16((qm * float(scale)).to(q.dtype), (qm * float(scale)).to(q.dtype))
        return qp, qm, qex2, ql, ql, q_pair
    if use_tour:
        c_lo = qv[:, :, :, :64].sum(dim=3).clamp(min=1.0)
        c_hi = qv[:, :, :, 64:].sum(dim=3).clamp(min=1.0)
        q_lo = torch.where(qv[:, :, :, :64].sum(dim=3) > 0, qf[:, :, :, :64].sum(dim=3) / c_lo, mu.squeeze(3)).to(q.dtype).contiguous()
        q_hi = torch.where(qv[:, :, :, 64:].sum(dim=3) > 0, qf[:, :, :, 64:].sum(dim=3) / c_hi, mu.squeeze(3)).to(q.dtype).contiguous()
        q_pair = pack_q_pair_16((q_lo.float() * float(scale)).to(q.dtype), (q_hi.float() * float(scale)).to(q.dtype))
        return qp, qm, qex2, q_lo, q_hi, q_pair

    dq = (qf - mu) * qv

    def half_mean(start: int) -> Tensor:
        count = qv[:, :, :, start : start + 64].sum(dim=3)
        total = qf[:, :, :, start : start + 64].sum(dim=3)
        return torch.where(count > 0, total / count.clamp_min(1.0), mu.squeeze(3))

    u = half_mean(0) - half_mean(64)
    u = u / (u.norm(dim=-1, keepdim=True) + 1e-8)
    for _ in range(int(pc_iters)):
        proj = torch.einsum("bhncd,bhnd->bhnc", dq, u)
        upd = torch.einsum("bhncd,bhnc->bhnd", dq, proj)
        nrm = upd.norm(dim=-1, keepdim=True)
        u = torch.where(nrm > 1e-8, upd / nrm.clamp_min(1e-8), u)
    proj = torch.einsum("bhncd,bhnd->bhnc", dq, u)
    vm4 = valid_m.view(B, H, nq, 128)
    m_hi = (proj >= 0.0) & vm4
    m_lo = (proj < 0.0) & vm4
    c_hi = m_hi.float().sum(dim=3, keepdim=True).clamp(min=1.0)
    c_lo = m_lo.float().sum(dim=3, keepdim=True).clamp(min=1.0)
    q_hi = torch.where(m_hi.any(dim=3, keepdim=True), (qf * m_hi.unsqueeze(-1)).sum(dim=3) / c_hi, mu.squeeze(3)).to(q.dtype).contiguous()
    q_lo = torch.where(m_lo.any(dim=3, keepdim=True), (qf * m_lo.unsqueeze(-1)).sum(dim=3) / c_lo, mu.squeeze(3)).to(q.dtype).contiguous()
    q_pair = pack_q_pair_16((q_lo.float() * float(scale)).to(q.dtype), (q_hi.float() * float(scale)).to(q.dtype))
    return qp, qm, qex2, q_lo, q_hi, q_pair


def fp8_row_quant(x: Tensor) -> tuple[Tensor, Tensor]:
    """Per-row symmetric FP8 E4M3 quantization (`float8_e4m3fn` on CUDA, E4M3-simulated FP32 on CPU)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1).clamp_min(1e-12)
    sc = (amax * (1.0 / FP8_MAX)).to(torch.float32).contiguous()
    scaled = (xf / sc.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
    if x.is_cuda and _has_fp8_dtype():
        return scaled.to(torch.float8_e4m3fn).contiguous(), sc
    if _has_fp8_dtype():
        try:
            q_sim = scaled.to(torch.float8_e4m3fn).float()
            return q_sim.contiguous(), sc
        except Exception:
            pass
    return scaled.contiguous(), sc


def fp8_gqa_matmul(q_fp8: Tensor, q_scale: Tensor, k_fp8: Tensor, k_scale: Tensor) -> Tensor:
    """Native GQA FP8 E4M3 score product `q_fp8 [B, Hq, M, D] @ k_fp8 [B, Hk, N, D]^T -> [B, Hq, M, N]` FP32."""
    B, Hq, M, D = q_fp8.shape
    Hk, N = k_fp8.shape[1], k_fp8.shape[2]
    gqa = Hq // Hk
    # Dequantized BF16/FP32 Tensor Core matmul or torch._scaled_mm on CUDA when M,N multiples of 16
    if (
        q_fp8.is_cuda
        and _has_fp8_dtype()
        and q_fp8.dtype == torch.float8_e4m3fn
        and k_fp8.dtype == torch.float8_e4m3fn
        and hasattr(torch, "_scaled_mm")
        and (D % 16 == 0)
    ):
        q_g = q_fp8.reshape(B * Hk, gqa * M, D)
        sq_g = q_scale.reshape(B * Hk, gqa * M, 1)
        Mg = gqa * M
        Mp = ((Mg + 15) // 16) * 16
        Np = ((N + 15) // 16) * 16
        if Mp <= 65536 and Np <= 65536:
            outs = []
            for bi in range(B * Hk):
                qa = q_g[bi]
                sa = sq_g[bi]
                kb = k_fp8.reshape(B * Hk, N, D)[bi]
                sb = k_scale.reshape(B * Hk, 1, N)[bi]
                if Mp != Mg:
                    qa = F.pad(qa.view(torch.uint8), (0, 0, 0, Mp - Mg), value=0).view(torch.float8_e4m3fn)
                    sa = F.pad(sa, (0, 0, 0, Mp - Mg), value=1.0)
                if Np != N:
                    kb = F.pad(kb.view(torch.uint8), (0, 0, 0, Np - N), value=0).view(torch.float8_e4m3fn)
                    sb = F.pad(sb, (0, Np - N, 0, 0), value=1.0)
                try:
                    mm = torch._scaled_mm(
                        qa.contiguous(),
                        kb.contiguous().t(),
                        scale_a=sa.contiguous(),
                        scale_b=sb.contiguous(),
                        out_dtype=torch.float32,
                    )
                    outs.append(mm[:Mg, :N])
                    continue
                except Exception:
                    pass
            if len(outs) == B * Hk:
                return torch.stack(outs, dim=0).reshape(B, Hq, M, N)

    qf = q_fp8.float() * q_scale.unsqueeze(-1)
    kf = k_fp8.float() * k_scale.unsqueeze(-1)
    if gqa == 1:
        return torch.matmul(qf, kf.transpose(-1, -2))
    return torch.matmul(qf.reshape(B, Hk, gqa * M, D), kf.transpose(-1, -2)).reshape(B, Hq, M, N)


if HAS_TRITON:

    @triton.jit
    def _fused_kv_block_stats_1d_kernel(
        KP_ptr, VP_ptr, BLKSZ_ptr,
        KMEAN_ptr, VMEAN_ptr, KVAR_ptr, VRES_ptr, HVNORM_BLK_ptr,
        Lk_pad, nk, Hk,
        sk_b, sk_l, sk_h,
        sv_b, sv_l, sv_h,
        BLOCK_K: tl.constexpr, SUB: tl.constexpr, D: tl.constexpr,
    ):
        """1D-grid deterministic K/V block stats (mean, var, V-residual lognorm, head log||v||) with ZERO FP32 atomics."""
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // nk
        blk = pid % nk
        b = bh // Hk
        h = bh % Hk
        bsz = tl.load(BLKSZ_ptr + blk).to(tl.int32)
        rd = tl.arange(0, D).to(tl.int64)
        base_r = blk * BLOCK_K

        k_base = KP_ptr + b * tl.cast(sk_b, tl.int64) + h * tl.cast(sk_h, tl.int64)
        v_base = VP_ptr + b * tl.cast(sv_b, tl.int64) + h * tl.cast(sv_h, tl.int64)
        skl64 = tl.cast(sk_l, tl.int64)
        svl64 = tl.cast(sv_l, tl.int64)

        k_acc = tl.zeros([D], dtype=tl.float32)
        k_acc2 = tl.zeros([D], dtype=tl.float32)
        v_acc = tl.zeros([D], dtype=tl.float32)

        for off in tl.static_range(0, BLOCK_K, SUB):
            loc = off + tl.arange(0, SUB)
            m = loc < bsz
            r = (base_r + loc).to(tl.int64)
            kx = tl.load(k_base + r[:, None] * skl64 + rd[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            vx = tl.load(v_base + r[:, None] * svl64 + rd[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            k_acc += tl.sum(kx, axis=0)
            k_acc2 += tl.sum(kx * kx, axis=0)
            v_acc += tl.sum(vx, axis=0)

        inv_c = 1.0 / tl.maximum(bsz.to(tl.float32), 1.0)
        k_mu = k_acc * inv_c
        v_mu = v_acc * inv_c
        k_var = tl.maximum(k_acc2 * inv_c - k_mu * k_mu, 0.0)

        out_off = (bh * nk + blk) * D + rd
        tl.store(KMEAN_ptr + out_off, k_mu)
        tl.store(VMEAN_ptr + out_off, v_mu)
        tl.store(KVAR_ptr + out_off, k_var)

        vres_sum = tl.zeros([], dtype=tl.float32)
        vnorm_sum = tl.zeros([], dtype=tl.float32)
        for off in tl.static_range(0, BLOCK_K, SUB):
            loc = off + tl.arange(0, SUB)
            m = loc < bsz
            r = (base_r + loc).to(tl.int64)
            vx = tl.load(v_base + r[:, None] * svl64 + rd[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            dv = vx - v_mu[None, :]
            vr = tl.log(tl.maximum(tl.sqrt(tl.maximum(tl.sum(dv * dv, axis=1), 1e-12)), 1e-6))
            vn = tl.log(tl.maximum(tl.sqrt(tl.maximum(tl.sum(vx * vx, axis=1), 1e-12)), 1e-6))
            vres_sum += tl.sum(tl.where(m, vr, 0.0), axis=0)
            vnorm_sum += tl.sum(tl.where(m, vn, 0.0), axis=0)

        tl.store(VRES_ptr + bh * nk + blk, vres_sum * inv_c)
        tl.store(HVNORM_BLK_ptr + bh * nk + blk, vnorm_sum)

    @triton.jit
    def _fp32_hist_hi_unpinned_1d_kernel(
        SC_ptr, BLKSZ_ptr, HIST_HI_ptr,
        nq, nk, kf, n_tiles_row,
        TILE: tl.constexpr,
    ):
        """Pass 1a: Exact deterministic 256-bin coarse BF16 histogram directly on FP32 scores (skips pinned `c < kf`)."""
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // n_tiles_row
        tid = pid % n_tiles_row
        N_tot = tl.cast(nq, tl.int64) * tl.cast(nk, tl.int64)
        idx = tid * TILE + tl.arange(0, TILE).to(tl.int64)
        in_m = idx < N_tot
        col = (idx % nk).to(tl.int32)
        unpinned = in_m & (col >= kf)
        bsz = tl.load(BLKSZ_ptr + col.to(tl.int64), mask=unpinned, other=0).to(tl.int32)
        valid = unpinned & (bsz > 0)
        val = tl.load(SC_ptr + bh * N_tot + idx, mask=valid, other=float("-inf")).to(tl.float32)
        ok = valid & (val > -1e30)
        xb = val.to(tl.uint32, bitcast=True)
        b16 = ((xb >> 16) & 0xFFFF).to(tl.int32)
        is_nan = (b16 & 0x7FFF) > 0x7F80
        is_neg = (b16 & 0x8000) != 0
        u = tl.where(is_nan, 0, tl.where(is_neg, (~b16) & 0xFFFF, b16 ^ 0x8000))
        hi = (u >> 8) & 0xFF
        h_loc = tl.histogram(hi, 256, mask=ok)
        bins = tl.arange(0, 256)
        tl.atomic_add(HIST_HI_ptr + bh * 256 + bins, h_loc)

    @triton.jit
    def _kkt_coarse_bin_per_head_1d_kernel(HIST_HI_ptr, K_HEAD_ptr, TARGET_HI_ptr, REM_IN_BIN_ptr):
        """Find exact coarse 8-bit bin `target_hi` and remaining count `rem` per head in O(1)."""
        bh = tl.program_id(0).to(tl.int64)
        k_req = tl.load(K_HEAD_ptr + bh).to(tl.int32)
        bins = tl.arange(0, 256)
        hc = tl.load(HIST_HI_ptr + bh * 256 + bins).to(tl.int32)
        tot = tl.sum(hc, axis=0)
        # Clamp k_tgt to [0, tot] so sparse heads with empty/filtered scores NEVER yield b_hi=0 -> NaN!
        k_tgt = tl.minimum(tl.maximum(k_req, 0), tot)
        prefix_incl = tl.cumsum(hc, axis=0)
        strictly_above = tot - prefix_incl
        above_or_eq = strictly_above + hc
        has_enough = (k_tgt > 0) & (above_or_eq >= k_tgt)
        b_hi = tl.where(
            k_tgt <= 0,
            254,
            tl.max(tl.where(has_enough, bins, 1), axis=0).to(tl.int32),
        )
        above_b = tl.sum(tl.where(bins == b_hi, strictly_above, 0), axis=0).to(tl.int32)
        rem = tl.where(k_tgt <= 0, 0, tl.maximum(k_tgt - above_b, 0))
        tl.store(TARGET_HI_ptr + bh, b_hi)
        tl.store(REM_IN_BIN_ptr + bh, rem)

    @triton.jit
    def _fp32_hist_lo_unpinned_1d_kernel(
        SC_ptr, BLKSZ_ptr, TARGET_HI_ptr, HIST_LO_ptr,
        nq, nk, kf, n_tiles_row,
        TILE: tl.constexpr,
    ):
        """Pass 1b: Exact deterministic 256-bin fine BF16 sub-histogram inside each head's winning coarse bin."""
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // n_tiles_row
        tid = pid % n_tiles_row
        N_tot = tl.cast(nq, tl.int64) * tl.cast(nk, tl.int64)
        t_hi = tl.load(TARGET_HI_ptr + bh).to(tl.int32)
        idx = tid * TILE + tl.arange(0, TILE).to(tl.int64)
        in_m = idx < N_tot
        col = (idx % nk).to(tl.int32)
        unpinned = in_m & (col >= kf)
        bsz = tl.load(BLKSZ_ptr + col.to(tl.int64), mask=unpinned, other=0).to(tl.int32)
        valid = unpinned & (bsz > 0)
        val = tl.load(SC_ptr + bh * N_tot + idx, mask=valid, other=float("-inf")).to(tl.float32)
        ok = valid & (val > -1e30)
        xb = val.to(tl.uint32, bitcast=True)
        b16 = ((xb >> 16) & 0xFFFF).to(tl.int32)
        is_nan = (b16 & 0x7FFF) > 0x7F80
        is_neg = (b16 & 0x8000) != 0
        u = tl.where(is_nan, 0, tl.where(is_neg, (~b16) & 0xFFFF, b16 ^ 0x8000))
        hi = (u >> 8) & 0xFF
        lo = u & 0xFF
        h_lo = tl.histogram(lo, 256, mask=ok & (hi == t_hi))
        bins = tl.arange(0, 256)
        tl.atomic_add(HIST_LO_ptr + bh * 256 + bins, h_lo)

    @triton.jit
    def _kkt_fine_tau_per_head_1d_kernel(HIST_LO_ptr, TARGET_HI_ptr, REM_IN_BIN_ptr, TAU_U16_ptr, TAU_F32_ptr):
        """Reconstruct 1-ULP exact 16-bit BF16 threshold `tau_u16` and FP32 `tau_f32` per head."""
        bh = tl.program_id(0).to(tl.int64)
        t_hi = tl.load(TARGET_HI_ptr + bh).to(tl.int32)
        rem = tl.load(REM_IN_BIN_ptr + bh).to(tl.int32)
        bins = tl.arange(0, 256)
        hc = tl.load(HIST_LO_ptr + bh * 256 + bins).to(tl.int32)
        tot = tl.sum(hc, axis=0)
        prefix_incl = tl.cumsum(hc, axis=0)
        strictly_above = tot - prefix_incl
        above_or_eq = strictly_above + hc
        has_enough = above_or_eq >= rem
        b_lo = tl.max(tl.where(has_enough, bins, 0), axis=0).to(tl.int32)
        cnt_ge = tl.sum(tl.where(bins == b_lo, above_or_eq, 0), axis=0).to(tl.int32)
        cnt_gt = tl.sum(tl.where(bins == b_lo, strictly_above, 0), axis=0).to(tl.int32)
        over = cnt_ge - rem
        under = rem - cnt_gt
        raw_u16 = (t_hi << 8) | b_lo
        tau_u16 = tl.where(
            rem <= 0,
            tl.minimum((t_hi + 1) << 8, 0xFF7F),
            tl.where((over > under) & (raw_u16 < 0xFF7F), raw_u16 + 1, raw_u16),
        )
        # Strictly clamp ordered u16 to finite BF16 range [0x0081, 0xFF7F] (NEVER +/-Inf or +/-NaN!)
        tau_u16 = tl.minimum(tl.maximum(tau_u16, 0x0081), 0xFF7F)
        is_nonneg = tau_u16 >= 0x8000
        b16 = tl.where(is_nonneg, tau_u16 ^ 0x8000, (~tau_u16) & 0xFFFF)
        tau_f = ((b16.to(tl.uint32)) << 16).to(tl.float32, bitcast=True)
        tau_f = tl.minimum(tl.maximum(tau_f, -1e6), 1e6)
        tl.store(TAU_U16_ptr + bh, tau_u16)
        tl.store(TAU_F32_ptr + bh, tau_f)

    @triton.jit
    def _kkt_select_pack_tail_1d_kernel(
        SC_ptr, BLKSZ_ptr, TAU_U16_ptr,
        SEL_IDX_ptr, CNT_ptr, TAIL_BIAS_ptr, ROW_TOKS_ptr,
        nq, nk, kf, max_sel_k, log_alpha,
        EMIT_TAIL: tl.constexpr, TILE: tl.constexpr,
    ):
        """1-launch fused threshold select + ascending index pack + tail_bias + kept_toks (ZERO sort, 100% deterministic!)."""
        row = tl.program_id(0).to(tl.int64)
        bh = row // tl.cast(nq, tl.int64)
        tau_u = tl.load(TAU_U16_ptr + bh).to(tl.int32)
        sc_base = SC_ptr + row * tl.cast(nk, tl.int64)
        sel_base = SEL_IDX_ptr + row * tl.cast(max_sel_k, tl.int64)
        tb_base = TAIL_BIAS_ptr + row * tl.cast(nk, tl.int64)

        off_out = tl.zeros((), dtype=tl.int32)
        kept_toks = tl.zeros((), dtype=tl.float32)
        best_val = tl.full((), -1e38, dtype=tl.float32)
        best_col = tl.full((), -1, dtype=tl.int32)

        for c0 in range(0, nk, TILE):
            cols = c0 + tl.arange(0, TILE)
            in_k = cols < nk
            bsz = tl.load(BLKSZ_ptr + cols.to(tl.int64), mask=in_k, other=0).to(tl.int32)
            valid_c = in_k & (bsz > 0)
            val = tl.load(sc_base + cols.to(tl.int64), mask=valid_c, other=float("-inf")).to(tl.float32)
            xb = val.to(tl.uint32, bitcast=True)
            b16 = ((xb >> 16) & 0xFFFF).to(tl.int32)
            is_nan = (b16 & 0x7FFF) > 0x7F80
            is_neg = (b16 & 0x8000) != 0
            u = tl.where(is_nan, 0, tl.where(is_neg, (~b16) & 0xFFFF, b16 ^ 0x8000))

            is_pin = valid_c & (cols < kf)
            want = is_pin | (valid_c & (val > -1e30) & (u >= tau_u))
            want_i = want.to(tl.int32)
            pos = off_out + tl.cumsum(want_i, axis=0) - 1
            kept = want & (pos < max_sel_k)

            tl.store(sel_base + pos.to(tl.int64), cols.to(tl.int32), mask=kept)
            bsz_f = tl.maximum(bsz.to(tl.float32), 1.0)
            if EMIT_TAIL:
                tb_v = tl.where(valid_c & (~kept), tl.log(bsz_f) + log_alpha, float("-inf"))
                tl.store(tb_base + cols.to(tl.int64), tb_v, mask=in_k)
            off_out = tl.minimum(off_out + tl.sum(want_i, axis=0), max_sel_k)
            kept_toks += tl.sum(tl.where(kept, bsz_f, 0.0), axis=0)

            sc_clean = tl.where(valid_c, val, -1e38)
            loc_max = tl.max(sc_clean, axis=0)
            loc_arg = tl.argmax(sc_clean, axis=0).to(tl.int32) + c0
            better = loc_max > best_val
            best_val = tl.where(better, loc_max, best_val)
            best_col = tl.where(better, loc_arg, best_col)

        if (off_out == 0) & (best_col >= 0):
            tl.store(sel_base, best_col)
            off_out = 1
            kept_toks = tl.load(BLKSZ_ptr + best_col.to(tl.int64)).to(tl.float32)
            if EMIT_TAIL:
                tl.store(tb_base + best_col.to(tl.int64), float("-inf"))

        tl.store(CNT_ptr + row, off_out)
        tl.store(ROW_TOKS_ptr + row, kept_toks)
        neg1 = tl.full([TILE], -1, dtype=tl.int32)
        for p0 in range(0, max_sel_k, TILE):
            if p0 + TILE > off_out:
                p = p0 + tl.arange(0, TILE)
                pm = (p >= off_out) & (p < max_sel_k)
                tl.store(sel_base + p.to(tl.int64), neg1, mask=pm)

    @triton.jit
    def _rms_rope_invperm_1gpu_kernel(
        QKV_ptr, WQ_ptr, WK_ptr, INV_ptr, ROPE_ptr,
        Q_OUT_ptr, K_OUT_ptr, V_OUT_ptr,
        M1, M2, EPS: tl.constexpr, MULTI: tl.constexpr, R: tl.constexpr,
    ):
        """1-GPU fused Q/K RMSNorm + split-half RoPE + inv_perm -> contiguous BF16 (Q, K, V) with ZERO FP32 spike!"""
        row = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        src = tl.load(INV_ptr + row).to(tl.int64)
        x = tl.arange(0, 16)[:, None].to(tl.int64)
        c = tl.arange(0, 128)[None, :].to(tl.int64)
        head = tl.where(x < 8, g * 8 + x, tl.where(x == 8, 64 + g, 72 + g))
        m_x = x < 10
        vals = tl.load(QKV_ptr + (src * 80 + head) * 128 + c, mask=m_x, other=0.0).to(tl.float32)

        m_off = ((src >= M1).to(tl.int64) + (src >= M2).to(tl.int64)) * 128 if MULTI else tl.zeros((), dtype=tl.int64)
        w = tl.where(x < 8, tl.load(WQ_ptr + m_off + c), tl.load(WK_ptr + m_off + c)).to(tl.float32)
        invrms = tl.rsqrt(tl.sum(vals * vals, axis=1) * 0.0078125 + EPS)
        norm = vals * invrms[:, None] * w

        HALF: tl.constexpr = R // 2
        in_rot = c < (2 * HALF)
        u = tl.where(c < HALF, c, c - HALF)
        pair = tl.where(c < HALF, c + HALF, c - HALF)
        sine = tl.load(ROPE_ptr + row * R + u, mask=in_rot, other=0.0).to(tl.float32)
        cosine = tl.load(ROPE_ptr + row * R + u + HALF, mask=in_rot, other=1.0).to(tl.float32)
        partner = tl.load(
            QKV_ptr + (src * 80 + head) * 128 + pair, mask=(x < 9) & in_rot, other=0.0
        ).to(tl.float32)
        wp = tl.where(
            x < 8,
            tl.load(WQ_ptr + m_off + pair, mask=in_rot, other=0.0),
            tl.load(WK_ptr + m_off + pair, mask=in_rot, other=0.0),
        ).to(tl.float32)
        other = partner * invrms[:, None] * wp
        v_rot = norm * cosine + other * tl.where(c < HALF, -sine, sine)

        z16 = tl.zeros([16, 1], dtype=tl.int64)
        tl.store(Q_OUT_ptr + (row * 64 + g * 8 + x) * 128 + c, v_rot.to(Q_OUT_ptr.dtype.element_ty), mask=x < 8)
        tl.store(K_OUT_ptr + (row * 8 + g) * 128 + c + z16, v_rot.to(K_OUT_ptr.dtype.element_ty), mask=x == 8)
        tl.store(V_OUT_ptr + (row * 8 + g) * 128 + c + z16, vals.to(V_OUT_ptr.dtype.element_ty), mask=x == 9)

    @triton.jit
    def _gate_perm_1gpu_kernel(OUT_ptr, G_ptr, PERM_ptr, Y_ptr):
        """1-GPU fused `out[perm] * sigmoid(g)` -> contiguous `[rows, 8192]` BF16 with ZERO FP32 spike!"""
        t = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        src = tl.load(PERM_ptr + t).to(tl.int64)
        i = tl.arange(0, 1024).to(tl.int64)
        v = tl.load(OUT_ptr + (src * 8 + g) * 1024 + i).to(tl.float32)
        gv = tl.load(G_ptr + t * 64 + g * 8 + (i // 128)).to(tl.float32)
        tl.store(Y_ptr + (t * 8 + g) * 1024 + i, (v * tl.sigmoid(gv)).to(Y_ptr.dtype.element_ty))

    @triton.jit
    def _bf16_hist_hi_1d_kernel(SC_U16_ptr, HIST_HI_ptr, N, n_tiles_n, TILE: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        bh = pid // n_tiles_n
        tid = pid % n_tiles_n
        idx = tid * TILE + tl.arange(0, TILE).to(tl.int64)
        m = idx < N
        bits = tl.load(SC_U16_ptr + bh * tl.cast(N, tl.int64) + idx, mask=m, other=0).to(tl.int32)
        is_nan = (bits & 0x7FFF) > 0x7F80
        is_neg = (bits & 0x8000) != 0
        u = tl.where(is_nan, 0, tl.where(is_neg, (~bits) & 0xFFFF, bits ^ 0x8000))
        hi = (u >> 8) & 0xFF
        h_local = tl.histogram(hi, 256, mask=m)
        bins = tl.arange(0, 256)
        tl.atomic_add(HIST_HI_ptr + bh * 256 + bins, h_local)

    @triton.jit
    def _kkt_cross_head_alloc_1d_kernel(
        HIST_HI_ptr, HSHIFT_ptr, RANK_K_OUT_ptr,
        Hq, N, k_target_tot, k_min, k_max,
        USE_HSHIFT: tl.constexpr,
    ):
        """Zero-sync 1-CTA 24-iter GPU histogram bisection for Floored Cross-Head KKT (`min_head >= k_min`)."""
        b = tl.program_id(0).to(tl.int64)
        bins = tl.arange(0, 256)
        n_i = N + tl.zeros((), dtype=tl.int32)
        k_min_i = k_min + tl.zeros((), dtype=tl.int32)
        k_max_i = k_max + tl.zeros((), dtype=tl.int32)
        k_min_f = k_min_i.to(tl.float32)
        k_max_f = k_max_i.to(tl.float32)
        k_tgt_f = (k_target_tot + tl.zeros((), dtype=tl.int32)).to(tl.float32)
        lo_t = -40.0
        hi_t = 20.0
        for _it in range(24):
            mid = 0.5 * (lo_t + hi_t)
            tot_cnt = 0.0
            for h in range(Hq):
                bh = b * Hq + h
                h_sh = tl.load(HSHIFT_ptr + bh) if USE_HSHIFT else 0.0
                x = mid - h_sh
                xb = x.to(tl.uint32, bitcast=True)
                b16 = ((xb >> 16) & 0xFFFF).to(tl.int32)
                is_neg = (b16 & 0x8000) != 0
                u = tl.where(is_neg, (~b16) & 0xFFFF, b16 ^ 0x8000)
                h_bin = (u >> 8) & 0xFF
                l_frac = (256.0 - (u & 0xFF).to(tl.float32)) * (1.0 / 256.0)
                hc = tl.load(HIST_HI_ptr + bh * 256 + bins).to(tl.float32)
                above = tl.sum(tl.where(bins > h_bin, hc, 0.0), axis=0)
                in_b = tl.sum(tl.where(bins == h_bin, hc, 0.0), axis=0)
                c_h = above + in_b * l_frac
                c_cl = tl.minimum(tl.maximum(c_h, k_min_f), k_max_f)
                tot_cnt += c_cl
            if tot_cnt > k_tgt_f:
                lo_t = mid
            else:
                hi_t = mid

        tau_star = 0.5 * (lo_t + hi_t)
        for h in range(Hq):
            bh = b * Hq + h
            h_sh = tl.load(HSHIFT_ptr + bh) if USE_HSHIFT else 0.0
            x = tau_star - h_sh
            xb = x.to(tl.uint32, bitcast=True)
            b16 = ((xb >> 16) & 0xFFFF).to(tl.int32)
            is_neg = (b16 & 0x8000) != 0
            u = tl.where(is_neg, (~b16) & 0xFFFF, b16 ^ 0x8000)
            h_bin = (u >> 8) & 0xFF
            l_frac = (256.0 - (u & 0xFF).to(tl.float32)) * (1.0 / 256.0)
            hc = tl.load(HIST_HI_ptr + bh * 256 + bins).to(tl.float32)
            above = tl.sum(tl.where(bins > h_bin, hc, 0.0), axis=0)
            in_b = tl.sum(tl.where(bins == h_bin, hc, 0.0), axis=0)
            c_h = above + in_b * l_frac
            k_i = tl.minimum(tl.maximum((c_h + 0.5).to(tl.int32), k_min_i), k_max_i)
            k_i = tl.minimum(tl.maximum(k_i, 1), n_i)
            tl.store(RANK_K_OUT_ptr + bh, k_i)


def _get_w6_workspace(device: torch.device) -> Any:
    if _w6_kernels is not None and hasattr(_w6_kernels, "get_sparse_workspace_pool"):
        try:
            return _w6_kernels.get_sparse_workspace_pool(device)
        except Exception:
            return None
    return None


def fused_q_prototypes_fp8_dispatch(
    q: Tensor,
    perm_pad: Tensor,
    valid_q: Tensor,
    scale: float,
    *,
    subq_mode: str = "pc",
    pc_iters: int = 1,
    need_bf16_halves: bool = True,
    use_w6: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute `(qp, qm, qex2, q_lo, q_hi, q_pair_fp8, q_pair_scale, q_proto_ex2)` with Worker 6 + standalone fallback."""
    B, _, H, D = q.shape
    nq = perm_pad.shape[-1] // 128
    if use_w6 and _w6_kernels is not None and hasattr(_w6_kernels, "fused_q_prototypes_fp8") and q.is_cuda:
        try:
            ws = _get_w6_workspace(q.device)
            res = _w6_kernels.fused_q_prototypes_fp8(
                q, perm_pad, valid_q, scale, subq_mode=subq_mode, pc_iters=pc_iters, workspace=ws
            )
            if isinstance(res, tuple) and len(res) == 6:
                qp, qm, qex2, q_pair_fp8, q_pair_scale, q_proto_ex2 = res
                if q_pair_fp8.shape in ((B, H, nq, 2, D), (B, H, 2 * nq, D)):
                    if need_bf16_halves:
                        qf5 = q_pair_fp8.reshape(B, H, nq, 2, D).float()
                        qs5 = q_pair_scale.reshape(B, H, nq, 2, 1).float()
                        q_2 = qf5 * qs5 / max(float(scale), 1e-12)
                        q_lo_w6 = q_2[:, :, :, 0].to(q.dtype)
                        q_hi_w6 = q_2[:, :, :, 1].to(q.dtype)
                    else:
                        q_lo_w6 = qm
                        q_hi_w6 = qm
                    return qp, qm.float(), qex2.float(), q_lo_w6, q_hi_w6, q_pair_fp8, q_pair_scale, q_proto_ex2.float()
        except Exception:
            pass

    qp, qm, qex2, q_lo, q_hi, _ = query_prototypes(
        q, perm_pad, valid_q, scale, compute_subq=True, subq_mode=subq_mode, pc_iters=pc_iters
    )
    q_proto_ex2 = (0.5 * (q_lo.float().square() + q_hi.float().square())).contiguous()
    q_cat = torch.stack([q_lo.float() * scale, q_hi.float() * scale], dim=3).reshape(B, H, 2 * nq, D)
    q_pair_fp8, q_pair_scale = fp8_row_quant(q_cat)
    return qp, qm, qex2, q_lo, q_hi, q_pair_fp8, q_pair_scale, q_proto_ex2


def fused_k_block_stats_fp8_dispatch(
    kp: Tensor,
    vp: Tensor,
    valid_blk_sz: Tensor,
    *,
    block_k: int = 128,
    use_w6: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute `(k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_lognorm, head_log_vnorm)` on `[B, Lk_pad, Hk, D]`."""
    B, Lk_pad, Hk, D = kp.shape
    nk = int(valid_blk_sz.numel())
    if use_w6 and _w6_kernels is not None and hasattr(_w6_kernels, "fused_k_block_stats_fp8") and kp.is_cuda and (block_k % 32 == 0):
        try:
            ws = _get_w6_workspace(kp.device)
            res = _w6_kernels.fused_k_block_stats_fp8(kp, vp, valid_blk_sz, block_k=block_k, workspace=ws)
            if isinstance(res, tuple) and len(res) == 7:
                km, vm, kv, k_fp8, k_sc, vres, hvn = res
                if km.shape == (B, Hk, nk, D) and k_fp8.shape == (B, Hk, nk, D):
                    return km.float(), vm.float(), kv.float(), k_fp8, k_sc, vres.float(), hvn.float().reshape(B, Hk)
        except Exception:
            pass

    dev = kp.device
    if _gpu_triton(kp) and kp.stride(-1) == 1 and vp.stride(-1) == 1 and (D & (D - 1)) == 0 and block_k in (64, 128):
        k_mean = torch.empty((B, Hk, nk, D), dtype=torch.float32, device=dev)
        v_mean = torch.empty((B, Hk, nk, D), dtype=torch.float32, device=dev)
        k_var = torch.empty((B, Hk, nk, D), dtype=torch.float32, device=dev)
        v_res = torch.empty((B, Hk, nk), dtype=torch.float32, device=dev)
        hv_blk = torch.empty((B, Hk, nk), dtype=torch.float32, device=dev)
        _fused_kv_block_stats_1d_kernel[(B * Hk * nk,)](
            kp, vp, valid_blk_sz.contiguous(),
            k_mean, v_mean, k_var, v_res, hv_blk,
            Lk_pad, nk, Hk,
            kp.stride(0), kp.stride(1), kp.stride(2),
            vp.stride(0), vp.stride(1), vp.stride(2),
            BLOCK_K=block_k, SUB=32, D=D, num_warps=4,
        )
        tot_valid = valid_blk_sz.float().sum().clamp_min(1.0)
        head_log_vnorm = (hv_blk.sum(dim=-1) / tot_valid).contiguous()
        v_res_centered = (v_res - v_res.mean(dim=-1, keepdim=True)).contiguous()
        k_blk_fp8, k_blk_scale = fp8_row_quant(k_mean)
        return k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_centered, head_log_vnorm

    # Exact PyTorch CPU / general fallback
    kp_b = kp.permute(0, 2, 1, 3).reshape(B, Hk, nk, block_k, D).float()
    vp_b = vp.permute(0, 2, 1, 3).reshape(B, Hk, nk, block_k, D).float()
    slot_idx = torch.arange(block_k, device=dev).view(1, 1, 1, block_k)
    v_mask = slot_idx < valid_blk_sz.view(1, 1, nk, 1)
    v_mask_f = v_mask.unsqueeze(-1).float()
    cnt = valid_blk_sz.float().clamp_min(1.0).view(1, 1, nk, 1)
    k_mean = (kp_b * v_mask_f).sum(dim=3) / cnt
    v_mean = (vp_b * v_mask_f).sum(dim=3) / cnt
    k_var = (((kp_b * kp_b) * v_mask_f).sum(dim=3) / cnt - k_mean * k_mean).clamp_min(0.0)
    dv = (vp_b - v_mean.unsqueeze(3)) * v_mask_f
    vr_tok = dv.norm(dim=-1).clamp_min(1e-6).log() * v_mask.float()
    v_res = vr_tok.sum(dim=3) / valid_blk_sz.float().clamp_min(1.0).view(1, 1, nk)
    v_res_centered = (v_res - v_res.mean(dim=-1, keepdim=True)).contiguous()
    vn_tok = vp_b.norm(dim=-1).clamp_min(1e-6).log() * v_mask.float()
    head_log_vnorm = (vn_tok.sum(dim=(2, 3)) / valid_blk_sz.float().sum().clamp_min(1.0)).contiguous()
    k_blk_fp8, k_blk_scale = fp8_row_quant(k_mean)
    return k_mean.contiguous(), v_mean.contiguous(), k_var.contiguous(), k_blk_fp8, k_blk_scale, v_res_centered, head_log_vnorm


def score_subq_2proto_fp8_dispatch(
    q_pair_fp8: Tensor,
    q_pair_scale: Tensor,
    k_blk_fp8: Tensor,
    k_blk_scale: Tensor,
    valid_blk_sz: Tensor,
    v_res_bias: Optional[Tensor] = None,
    beta_kbias: float = 0.0,
    *,
    share_gqa_router: bool = False,
    kkt_global: bool = True,
    use_w6: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """2-Prototype FP8 Sub-Q block scoring returning `(logp_scores [B,H_out,nq,nk], lse0 [B,H_out,nq], lse_delta [B,H_out,nq])`."""
    if q_pair_fp8.ndim == 5:
        B, Hq, nq, _, D = q_pair_fp8.shape
    else:
        B, Hq, nq2, D = q_pair_fp8.shape
        nq = nq2 // 2
    Hk, nk = k_blk_fp8.shape[1], k_blk_fp8.shape[2]
    gqa = Hq // Hk
    H_out = Hk if (share_gqa_router and gqa > 1) else Hq

    if use_w6 and _w6_kernels is not None and hasattr(_w6_kernels, "score_subq_2proto_fp8") and q_pair_fp8.is_cuda:
        try:
            ws = _get_w6_workspace(q_pair_fp8.device)
            res = _w6_kernels.score_subq_2proto_fp8(
                q_pair_fp8,
                q_pair_scale,
                k_blk_fp8,
                k_blk_scale,
                valid_blk_sz,
                v_res_bias=v_res_bias,
                beta_kbias=beta_kbias,
                share_gqa_router=bool(share_gqa_router and gqa > 1),
                combine="logaddexp",
                normalize_lse=kkt_global,
                return_lse=True,
                workspace=ws,
            )
            if isinstance(res, tuple) and len(res) == 3:
                sc, l0, dl = res
                if sc.shape == (B, H_out, nq, nk):
                    return sc.float(), l0.float(), dl.float()
        except Exception:
            pass

    qf4 = q_pair_fp8.reshape(B, Hq, 2 * nq, D)
    qs3 = q_pair_scale.reshape(B, Hq, 2 * nq)
    if share_gqa_router and gqa > 1:
        q_deq_g = (qf4.float() * qs3.float().unsqueeze(-1)).view(B, Hk, gqa, 2 * nq, D).mean(dim=2)
        qf4, qs3 = fp8_row_quant(q_deq_g)
    raw2 = fp8_gqa_matmul(qf4, qs3, k_blk_fp8, k_blk_scale).view(B, H_out, nq, 2, nk)
    empty = valid_blk_sz <= 0
    log_sz = torch.where(empty, torch.full_like(valid_blk_sz, float("-inf"), dtype=torch.float32), valid_blk_sz.float().clamp_min(1.0).log())
    s0 = raw2[:, :, :, 0, :] + log_sz.view(1, 1, 1, nk)
    s1 = raw2[:, :, :, 1, :] + log_sz.view(1, 1, 1, nk)

    lse0 = torch.logsumexp(s0, dim=-1)  # [B, H_out, nq]
    lse1 = torch.logsumexp(s1, dim=-1)  # [B, H_out, nq]
    lse_delta = (lse0 - lse1).contiguous()

    lse0_safe = torch.where(torch.isfinite(lse0), lse0, torch.zeros_like(lse0)).unsqueeze(-1)
    lse1_safe = torch.where(torch.isfinite(lse1), lse1, torch.zeros_like(lse1)).unsqueeze(-1)
    if kkt_global:
        a = s0 - lse0_safe
        b = s1 - lse1_safe
    else:
        a = s0
        b = s1 + (lse0_safe - lse1_safe)

    t = (1.0 - 0.34 * (a - b).abs()).clamp_min(0.0)
    sc = torch.maximum(a, b) + _LN2 * (t * t)
    if beta_kbias > 0.0 and v_res_bias is not None:
        vb = v_res_bias.float()
        if vb.shape[1] == Hk and H_out == Hq and gqa > 1:
            vb = vb.unsqueeze(2).expand(B, Hk, gqa, nk).reshape(B, Hq, nk)
        sc = sc + float(beta_kbias) * vb.unsqueeze(2)
    sc = sc.masked_fill(empty.view(1, 1, 1, nk), float("-inf"))
    return sc.contiguous(), lse0.contiguous(), lse_delta


def _allocate_floored_kkt_head_budgets(
    scores: Tensor,          # [B, H, nq, nk] float32 (unpinned finite log-probs; pinned cols masked out)
    head_shift: Tensor,      # [B, H] float32 (+log||v_h|| centered shift)
    k_target_per_head: int,  # target non-pinned pairs per head
    k_min_per_head: int,     # hard floor non-pinned pairs per head
    k_max_per_head: int,     # cap non-pinned pairs per head
) -> tuple[Tensor, Tensor]:
    """Zero-sync GPU 24-iter histogram bisection (or exact CPU bisection) returning `(k_head [B, H] int64, tau_h [B, H] fp32)`.

    Guarantees:
      1. Every head satisfies `k_min_per_head <= k_head[b, h] <= k_max_per_head` (hard `d_head_min` floor!).
      2. Total work across heads `sum_h k_head[b, h] == H * k_target_per_head` is strictly conserved!
    """
    B, H, nq, nk = scores.shape
    N = nq * nk
    dev = scores.device
    k_min_c = max(0, min(N, int(k_min_per_head)))
    k_max_c = max(k_min_c, min(N, int(k_max_per_head)))
    k_tgt_c = max(k_min_c, min(k_max_c, int(k_target_per_head)))
    total_target = H * k_tgt_c

    if H <= 1 or k_min_c == k_max_c:
        kh = torch.full((B, H), k_tgt_c, dtype=torch.int64, device=dev)
        return kh, torch.zeros((B, H), dtype=torch.float32, device=dev)

    if _gpu_triton(scores) and N > 0:
        bh = B * H
        sc_bf16 = scores.to(torch.bfloat16).contiguous()
        sc_u16 = sc_bf16.view(bh, N).view(torch.uint16)
        hist_hi = torch.zeros((bh, 256), dtype=torch.int32, device=dev)
        TILE = 4096
        nt_n = triton.cdiv(N, TILE)
        _bf16_hist_hi_1d_kernel[(bh * nt_n,)](sc_u16, hist_hi, N, nt_n, TILE=TILE, num_warps=4)
        rank_k = torch.empty((bh,), dtype=torch.int32, device=dev)
        use_sh = head_shift is not None
        hsh_arg = head_shift.reshape(bh).float().contiguous() if use_sh else torch.zeros((bh,), dtype=torch.float32, device=dev)
        _kkt_cross_head_alloc_1d_kernel[(B,)](
            hist_hi, hsh_arg, rank_k,
            H, N, total_target, max(1, k_min_c) if N > 0 else 0, max(1, k_max_c),
            USE_HSHIFT=use_sh, num_warps=4,
        )
        kh = rank_k.view(B, H).to(torch.int64).clamp(k_min_c, k_max_c)
    else:
        flat = scores.reshape(B, H, N)
        h_sh = head_shift.reshape(B, H)
        kh = torch.empty((B, H), dtype=torch.int64, device=dev)
        for bi in range(B):
            lo_t, hi_t = -40.0, 20.0
            for _ in range(24):
                mid = 0.5 * (lo_t + hi_t)
                # Keep iff log_p + h_sh >= mid <=> log_p >= mid - h_sh
                cnts = (flat[bi] >= (mid - h_sh[bi]).unsqueeze(-1)).float().sum(dim=-1).clamp(k_min_c, k_max_c)
                if float(cnts.sum().item()) > float(total_target):
                    lo_t = mid
                else:
                    hi_t = mid
            tau_s = 0.5 * (lo_t + hi_t)
            cnts = (flat[bi] >= (tau_s - h_sh[bi]).unsqueeze(-1)).float().sum(dim=-1).round().to(torch.int64).clamp(k_min_c, k_max_c)
            kh[bi].copy_(cnts)

    # Exact work-conservation adjustment across unclamped heads (pure tensor ops on GPU, zero host sync on CUDA!)
    diff = total_target - kh.sum(dim=-1, keepdim=True)  # [B, 1]
    # Distribute any rounding residual +/-1 per head deterministically while keeping [k_min_c, k_max_c]
    for _ in range(2):
        rem = total_target - kh.sum(dim=-1)  # [B]
        can_add = (kh < k_max_c).to(torch.int64)
        can_sub = (kh > k_min_c).to(torch.int64)
        add_rank = can_add.cumsum(dim=-1)
        sub_rank = can_sub.cumsum(dim=-1)
        inc = ((rem.unsqueeze(-1) > 0) & (can_add > 0) & (add_rank <= rem.unsqueeze(-1))).to(torch.int64)
        dec = ((rem.unsqueeze(-1) < 0) & (can_sub > 0) & (sub_rank <= (-rem).unsqueeze(-1))).to(torch.int64)
        kh = (kh + inc - dec).clamp(k_min_c, k_max_c)
        rem2 = total_target - kh.sum(dim=-1)
        # If multiple units per head remain, add proportional share on eligible heads
        elig_up = (kh < k_max_c) & (rem2.unsqueeze(-1) > 0)
        elig_dn = (kh > k_min_c) & (rem2.unsqueeze(-1) < 0)
        n_up = elig_up.sum(dim=-1, keepdim=True).clamp_min(1)
        n_dn = elig_dn.sum(dim=-1, keepdim=True).clamp_min(1)
        step_up = torch.where(elig_up, torch.minimum(k_max_c - kh, (rem2.unsqueeze(-1).clamp_min(0) // n_up)), torch.zeros_like(kh))
        step_dn = torch.where(elig_dn, torch.minimum(kh - k_min_c, ((-rem2).unsqueeze(-1).clamp_min(0) // n_dn)), torch.zeros_like(kh))
        kh = (kh + step_up - step_dn).clamp(k_min_c, k_max_c)
    del diff
    return kh, torch.zeros((B, H), dtype=torch.float32, device=dev)


def floored_cross_head_kkt_select(
    logp_scores: Tensor,          # [B, Hq, nq, nk] float32
    lse0: Tensor,                 # [B, Hq, nq] float32
    valid_blk_sz: Tensor,         # [nk] int32
    target_density: float,
    *,
    n_pin_k_blks: int = 0,
    kkt_global: bool = True,
    kkt_cross_head: bool = True,
    kkt_cross_vnorm: bool = True,
    head_log_vnorm: Optional[Tensor] = None,  # [B, Hk] or [B, Hq]
    d_head_min: float = 0.18,
    d_cap_max: float = 0.85,
    tail_alpha: float = 1.0,
    emit_tail_bias: bool = True,
    exact_head_budgets: Optional[Tensor] = None,  # [B, Hq] int64 override for 8-head chunked streaming
) -> tuple[BlockSelection, Optional[Tensor]]:
    """Select K-blocks per Q-block using Floored Cross-Head KKT + `+log||v_h||` calibration + mandatory K pinning."""
    B, Hq, nq, nk = logp_scores.shape
    dev = logp_scores.device
    d_call = max(0.0, min(1.0, float(target_density)))
    non_empty_k = valid_blk_sz > 0
    kf = max(0, min(int(n_pin_k_blks), nk))

    # Row-level floor & cap
    lo_k = max(1, kf) if nk > 0 else 0
    d_cap_eff = max(float(d_cap_max), min(1.0, d_call + 0.10))
    hi_k = min(nk, max(lo_k, int(math.ceil(d_cap_eff * nk))))

    # Target total selected blocks per head
    k_target_row = max(lo_k, min(hi_k, int(round(d_call * nk))))
    k_target_head = nq * k_target_row

    # Hard head-density floor (`min_head_density >= d_head_min` whenever `d_call >= d_head_min`!)
    if d_call >= float(d_head_min):
        d_min_eff = float(d_head_min)
    else:
        d_min_eff = d_call * 0.75
    k_min_row_avg = max(lo_k, min(k_target_row, int(math.ceil(d_min_eff * nk))))
    k_min_head = max(nq * lo_k, min(k_target_head, int(math.ceil(d_min_eff * nq * nk))))
    k_min_head = max(k_min_head, nq * k_min_row_avg) if k_target_head >= nq * k_min_row_avg else k_min_head
    k_max_head = min(nq * hi_k, max(k_target_head, int(math.floor(d_cap_eff * nq * nk))))

    # Zero-Sort O(N) 2-pass Triton Floored Cross-Head KKT fast path on CUDA!
    # Eliminates TWO massive O(N log N) `torch.sort` calls over 51M (5s) / 201M (10s) elements and >4 GiB VRAM!
    if (
        kkt_global
        and _gpu_triton(logp_scores)
        and exact_head_budgets is None
        and nk > 0
        and nq > 0
        and logp_scores.dtype == torch.float32
    ):
        sc_c = logp_scores.contiguous()
        bsz_c = valid_blk_sz.to(device=dev, dtype=torch.int32).contiguous()
        bh_tot = B * Hq
        N_tot = nq * nk
        TILE_H = 4096
        nt_row = triton.cdiv(N_tot, TILE_H)

        # Pass 1a: Exact deterministic 256-bin coarse BF16 histogram over unpinned valid entries
        hist_hi = torch.zeros((bh_tot, 256), dtype=torch.int32, device=dev)
        _fp32_hist_hi_unpinned_1d_kernel[(bh_tot * nt_row,)](
            sc_c, bsz_c, hist_hi, nq, nk, kf, nt_row, TILE=TILE_H, num_warps=4
        )

        extra_tgt = max(0, k_target_head - nq * kf)
        extra_min = max(0, min(extra_tgt, k_min_head - nq * kf))
        extra_max = min(nq * max(0, hi_k - kf), max(extra_tgt, k_max_head - nq * kf))

        if kkt_cross_head and Hq > 1 and extra_min < extra_max:
            if kkt_cross_vnorm and head_log_vnorm is not None:
                hvn = head_log_vnorm.float()
                if hvn.shape[1] != Hq:
                    gqa_h = Hq // hvn.shape[1]
                    hvn = hvn.unsqueeze(2).expand(B, hvn.shape[1], gqa_h).reshape(B, Hq)
                h_shift_f = (hvn - hvn.mean(dim=-1, keepdim=True)).reshape(bh_tot).contiguous()
                use_sh = True
            else:
                h_shift_f = torch.zeros((bh_tot,), dtype=torch.float32, device=dev)
                use_sh = False
            rank_k = torch.empty((bh_tot,), dtype=torch.int32, device=dev)
            _kkt_cross_head_alloc_1d_kernel[(B,)](
                hist_hi, h_shift_f, rank_k,
                Hq, N_tot, Hq * extra_tgt, max(1, extra_min) if extra_max > 0 else 0, max(1, extra_max),
                USE_HSHIFT=use_sh, num_warps=4,
            )
            kh = rank_k.view(B, Hq).to(torch.int64).clamp(extra_min, extra_max)
            # Exact deterministic work-conservation adjustment across unclamped heads
            total_target = Hq * extra_tgt
            for _ in range(2):
                rem_w = total_target - kh.sum(dim=-1)
                can_add = (kh < extra_max).to(torch.int64)
                can_sub = (kh > extra_min).to(torch.int64)
                inc = ((rem_w.unsqueeze(-1) > 0) & (can_add > 0) & (can_add.cumsum(dim=-1) <= rem_w.unsqueeze(-1))).to(torch.int64)
                dec = ((rem_w.unsqueeze(-1) < 0) & (can_sub > 0) & (can_sub.cumsum(dim=-1) <= (-rem_w).unsqueeze(-1))).to(torch.int64)
                kh = (kh + inc - dec).clamp(extra_min, extra_max)
                rem2 = total_target - kh.sum(dim=-1)
                elig_up = (kh < extra_max) & (rem2.unsqueeze(-1) > 0)
                elig_dn = (kh > extra_min) & (rem2.unsqueeze(-1) < 0)
                step_up = torch.where(elig_up, torch.minimum(extra_max - kh, rem2.unsqueeze(-1).clamp_min(0) // elig_up.sum(dim=-1, keepdim=True).clamp_min(1)), torch.zeros_like(kh))
                step_dn = torch.where(elig_dn, torch.minimum(kh - extra_min, (-rem2).unsqueeze(-1).clamp_min(0) // elig_dn.sum(dim=-1, keepdim=True).clamp_min(1)), torch.zeros_like(kh))
                kh = (kh + step_up - step_dn).clamp(extra_min, extra_max)
            k_head_i32 = kh.reshape(bh_tot).to(torch.int32).contiguous()
        else:
            k_head_i32 = torch.full((bh_tot,), extra_tgt, dtype=torch.int32, device=dev)

        # Pass 1b: Exact 16-bit BF16 fine threshold `tau_u16` & `tau_f32` per head
        target_hi = torch.empty((bh_tot,), dtype=torch.int32, device=dev)
        rem_in_bin = torch.empty((bh_tot,), dtype=torch.int32, device=dev)
        _kkt_coarse_bin_per_head_1d_kernel[(bh_tot,)](hist_hi, k_head_i32, target_hi, rem_in_bin, num_warps=4)
        hist_lo = torch.zeros((bh_tot, 256), dtype=torch.int32, device=dev)
        _fp32_hist_lo_unpinned_1d_kernel[(bh_tot * nt_row,)](
            sc_c, bsz_c, target_hi, hist_lo, nq, nk, kf, nt_row, TILE=TILE_H, num_warps=4
        )
        tau_u16 = torch.empty((bh_tot,), dtype=torch.int32, device=dev)
        tau_f32 = torch.empty((bh_tot,), dtype=torch.float32, device=dev)
        _kkt_fine_tau_per_head_1d_kernel[(bh_tot,)](hist_lo, target_hi, rem_in_bin, tau_u16, tau_f32, num_warps=4)

        # Pass 2: 1-launch fused threshold select + ascending index pack + tail_bias + kept_toks
        max_sel_k = max(1, min(nk, hi_k))
        sel_idx = torch.empty((B, Hq, nq, max_sel_k), dtype=torch.int32, device=dev)
        counts = torch.empty((B, Hq, nq), dtype=torch.int32, device=dev)
        row_toks = torch.empty((B, Hq, nq), dtype=torch.float32, device=dev)
        tail_bias = torch.empty((B, Hq, nq, nk), dtype=torch.float32, device=dev) if emit_tail_bias else None
        tb_arg = tail_bias if tail_bias is not None else row_toks
        _kkt_select_pack_tail_1d_kernel[(bh_tot * nq,)](
            sc_c, bsz_c, tau_u16,
            sel_idx, counts, tb_arg, row_toks,
            nq, nk, kf, max_sel_k, math.log(float(tail_alpha)),
            EMIT_TAIL=emit_tail_bias, TILE=128, num_warps=4,
        )
        tot_k_tok = bsz_c.float().sum().clamp_min(1.0)
        head_densities = (row_toks.sum(dim=-1) / (nq * tot_k_tok)).contiguous()
        tau_h = tau_f32.view(B, Hq).contiguous()
        th_raw = (tau_h.unsqueeze(-1) + torch.where(torch.isfinite(lse0), lse0, torch.zeros_like(lse0))).contiguous()
        return (
            BlockSelection(
                idx=sel_idx,
                count=counts,
                attended_mask=None,
                head_densities=head_densities,
                tau_h=tau_h,
                th_raw=th_raw,
            ),
            tail_bias,
        )

    # Memory guard for 1-GPU 64-head `10s 720p` (`L ~ 229K`, `64 * 1790 * 1790 = 205M` pairs):
    # Compute global 64-head KKT budgets first via 256-bin histogram (zero int64 sort allocation!), then
    # execute row sort & selection in 8-head slices so transient workspace stays strictly `<= 2.2 GiB <= 3.5 GiB`!
    if exact_head_budgets is None and logp_scores.numel() > 32_000_000 and Hq > 8:
        if kkt_global and kkt_cross_head:
            if kkt_cross_vnorm and head_log_vnorm is not None:
                hvn = head_log_vnorm.float()
                if hvn.shape[1] != Hq:
                    gqa_h = Hq // hvn.shape[1]
                    hvn = hvn.unsqueeze(2).expand(B, hvn.shape[1], gqa_h).reshape(B, Hq)
                h_shift_all = hvn - hvn.mean(dim=-1, keepdim=True)
            else:
                h_shift_all = torch.zeros((B, Hq), dtype=torch.float32, device=dev)
            unpinned_sc = logp_scores[..., kf:] if kf < nk else logp_scores[..., :0]
            glob_k_head, _ = _allocate_floored_kkt_head_budgets(
                unpinned_sc,
                h_shift_all,
                max(0, k_target_head - nq * kf),
                max(0, k_min_head - nq * kf),
                max(0, k_max_head - nq * kf),
            )
            glob_k_head = (glob_k_head + nq * kf).clamp(nq * lo_k, nq * hi_k)
        else:
            glob_k_head = torch.full((B, Hq), k_target_head, dtype=torch.int64, device=dev)

        max_w = max(1, hi_k if kkt_global else k_target_row)
        idx_all = torch.full((B, Hq, nq, min(max_w, nk)), -1, dtype=torch.int32, device=dev)
        cnt_all = torch.empty((B, Hq, nq), dtype=torch.int32, device=dev)
        hd_all = torch.empty((B, Hq), dtype=torch.float32, device=dev)
        tau_all = torch.empty((B, Hq), dtype=torch.float32, device=dev)
        th_all = torch.empty((B, Hq, nq), dtype=torch.float32, device=dev)
        tb_all = torch.empty((B, Hq, nq, nk), dtype=torch.float32, device=dev) if emit_tail_bias else None

        for h0 in range(0, Hq, 8):
            h1 = min(Hq, h0 + 8)
            sel_sub, tb_sub = floored_cross_head_kkt_select(
                logp_scores[:, h0:h1],
                lse0[:, h0:h1],
                valid_blk_sz,
                target_density,
                n_pin_k_blks=n_pin_k_blks,
                kkt_global=kkt_global,
                kkt_cross_head=False,
                kkt_cross_vnorm=False,
                d_head_min=d_head_min,
                d_cap_max=d_cap_max,
                tail_alpha=tail_alpha,
                emit_tail_bias=emit_tail_bias,
                exact_head_budgets=glob_k_head[:, h0:h1],
            )
            w_sub = sel_sub.idx.shape[-1]
            idx_all[:, h0:h1, :, :w_sub] = sel_sub.idx
            cnt_all[:, h0:h1] = sel_sub.count
            if sel_sub.head_densities is not None:
                hd_all[:, h0:h1] = sel_sub.head_densities
            if sel_sub.tau_h is not None:
                tau_all[:, h0:h1] = sel_sub.tau_h
            if sel_sub.th_raw is not None:
                th_all[:, h0:h1] = sel_sub.th_raw
            if tb_all is not None and tb_sub is not None:
                tb_all[:, h0:h1] = tb_sub

        return (
            BlockSelection(
                idx=idx_all,
                count=cnt_all,
                attended_mask=None,
                head_densities=hd_all,
                tau_h=tau_all,
                th_raw=th_all,
            ),
            tb_all,
        )

    # Prepare scores with pinned K-blocks forced to +inf and empty K-blocks forced to -inf
    rank_scores = logp_scores.float().clone()
    rank_scores.masked_fill_(~non_empty_k.view(1, 1, 1, nk), float("-inf"))
    if kf > 0:
        rank_scores[..., :kf] = float("inf")

    if not kkt_global:
        # Per-row top-k selection
        sorted_vals, sorted_cols = torch.sort(rank_scores, dim=-1, descending=True, stable=True)
        keep_sorted = torch.arange(nk, device=dev).view(1, 1, 1, nk) < k_target_row
        keep_map = torch.zeros((B, Hq, nq, nk), dtype=torch.bool, device=dev)
        keep_map.scatter_(-1, sorted_cols, keep_sorted)
        keep_map = keep_map & non_empty_k.view(1, 1, 1, nk)
        th_norm = sorted_vals[..., max(0, k_target_row - 1)]
        tau_h = th_norm.mean(dim=-1)
    else:
        # Sort each row descending: first `lo_k` slots are guaranteed (includes all `kf` pinned non-video K-blocks!)
        sorted_vals, sorted_cols = torch.sort(rank_scores, dim=-1, descending=True, stable=True)
        keep_sorted = torch.zeros((B, Hq, nq, nk), dtype=torch.bool, device=dev)
        if lo_k > 0:
            keep_sorted[..., :lo_k] = True

        pool_w = hi_k - lo_k
        if pool_w > 0:
            pool_vals = sorted_vals[..., lo_k:hi_k]  # [B, Hq, nq, pool_w]
            if exact_head_budgets is not None:
                extra_head = (exact_head_budgets.to(device=dev, dtype=torch.int64) - nq * lo_k).clamp(0, nq * pool_w)
            elif kkt_cross_head and Hq > 1:
                if kkt_cross_vnorm and head_log_vnorm is not None:
                    hvn = head_log_vnorm.float()
                    if hvn.shape[1] != Hq:
                        gqa = Hq // hvn.shape[1]
                        hvn = hvn.unsqueeze(2).expand(B, hvn.shape[1], gqa).reshape(B, Hq)
                    h_shift = hvn - hvn.mean(dim=-1, keepdim=True)
                else:
                    h_shift = torch.zeros((B, Hq), dtype=torch.float32, device=dev)

                extra_tgt = max(0, k_target_head - nq * lo_k)
                extra_min = max(0, min(extra_tgt, k_min_head - nq * lo_k))
                extra_max = min(nq * pool_w, max(extra_tgt, k_max_head - nq * lo_k))
                extra_head, _ = _allocate_floored_kkt_head_budgets(
                    pool_vals, h_shift, extra_tgt, extra_min, extra_max
                )  # [B, Hq] int64
            else:
                extra_tgt = max(0, min(nq * pool_w, k_target_head - nq * lo_k))
                extra_head = torch.full((B, Hq), extra_tgt, dtype=torch.int64, device=dev)

            pool_flat = pool_vals.reshape(B, Hq, nq * pool_w)
            max_extra = min(nq * pool_w, int(extra_head.max().item())) if not extra_head.is_cuda else min(
                nq * pool_w, max(0, k_max_head - nq * lo_k)
            )
            if max_extra > 0:
                # 100% deterministic stable sort (avoids CUDA torch.topk non-deterministic tie-breaking!)
                sorted_p_vals, sorted_p_idx = torch.sort(pool_flat, dim=-1, descending=True, stable=True)
                top_idx = sorted_p_idx[..., :max_extra]  # [B, Hq, max_extra]
                top_vals = sorted_p_vals[..., :max_extra]
                slot_ar = torch.arange(max_extra, device=dev).view(1, 1, max_extra)
                valid_top = slot_ar < extra_head.unsqueeze(-1)
                pool_mask = torch.zeros((B, Hq, nq * pool_w + 1), dtype=torch.bool, device=dev)
                pool_mask.scatter_(2, torch.where(valid_top, top_idx, nq * pool_w), True)
                keep_sorted[..., lo_k:hi_k] = pool_mask[..., : nq * pool_w].view(B, Hq, nq, pool_w)
                last_pos = (extra_head - 1).clamp(0, max_extra - 1).unsqueeze(-1)
                tau_h = torch.where(
                    extra_head > 0,
                    torch.gather(top_vals, 2, last_pos).squeeze(-1),
                    sorted_vals[..., max(0, lo_k - 1)].mean(dim=-1),
                )
                del sorted_p_vals, sorted_p_idx, top_idx, top_vals, pool_mask
            else:
                tau_h = sorted_vals[..., max(0, lo_k - 1)].mean(dim=-1)
        else:
            tau_h = sorted_vals[..., max(0, lo_k - 1)].mean(dim=-1)

        keep_map = torch.zeros((B, Hq, nq, nk), dtype=torch.bool, device=dev)
        keep_map.scatter_(-1, sorted_cols, keep_sorted)
        keep_map = keep_map & non_empty_k.view(1, 1, 1, nk)
        th_norm = tau_h.unsqueeze(-1).expand(B, Hq, nq)
        del sorted_vals, sorted_cols, keep_sorted

    # Pack boolean `keep_map [B, Hq, nq, nk]` into ascending `sel_idx [B, Hq, nq, max_sel_k]` (-1 padded)
    max_sel_k = max(1, min(nk, hi_k if kkt_global else k_target_row))
    if _gpu_triton(keep_map) and nk > 0:
        n_rows_pack = B * Hq * nq
        sel_idx = torch.empty((B, Hq, nq, max_sel_k), dtype=torch.int32, device=dev)
        counts = torch.empty((B, Hq, nq), dtype=torch.int32, device=dev)
        _pack_keep_map_1d_kernel[(n_rows_pack,)](
            keep_map.view(torch.uint8).contiguous(),
            sel_idx,
            counts,
            nk,
            max_sel_k,
            TILE=128,
            num_warps=4,
        )
    else:
        counts = keep_map.sum(dim=-1, dtype=torch.int32)  # [B, Hq, nq]
        if not counts.is_cuda:
            max_sel_k = max(1, min(nk, int(counts.max().item())))
        col_ids = torch.arange(nk, device=dev, dtype=torch.int32).view(1, 1, 1, nk).expand(B, Hq, nq, nk)
        sentinel = nk + 1
        masked_cols = torch.where(keep_map, col_ids, torch.full_like(col_ids, sentinel))
        packed_cols = torch.sort(masked_cols, dim=-1, stable=True).values[..., :max_sel_k]
        sel_idx = torch.where(packed_cols < nk, packed_cols, torch.full_like(packed_cols, -1)).contiguous()

    # Exact token-weighted per-head actual density [B, Hq]
    bsz_f = valid_blk_sz.float().view(1, 1, 1, nk)
    tot_k_tok = valid_blk_sz.float().sum().clamp_min(1.0)
    head_densities = ((keep_map.float() * bsz_f).sum(dim=(-1, -2)) / (nq * tot_k_tok)).contiguous()

    th_raw = (th_norm + torch.where(torch.isfinite(lse0), lse0, torch.zeros_like(lse0))).contiguous()

    tail_bias: Optional[Tensor] = None
    if emit_tail_bias:
        log_alpha = math.log(float(tail_alpha))
        unselected_valid = (~keep_map) & non_empty_k.view(1, 1, 1, nk)
        log_rem = valid_blk_sz.float().clamp_min(1.0).log().view(1, 1, 1, nk) + log_alpha
        tail_bias = torch.where(unselected_valid, log_rem.expand(B, Hq, nq, nk), torch.full((B, Hq, nq, nk), float("-inf"), dtype=torch.float32, device=dev)).contiguous()

    sel = BlockSelection(
        idx=sel_idx,
        count=counts.contiguous(),
        attended_mask=keep_map,
        head_densities=head_densities,
        tau_h=tau_h.contiguous(),
        th_raw=th_raw,
    )
    return sel, tail_bias


# ===========================================================================
# 4. L1 Bivariate Truncated-Normal MGF Tail Compensation (`correct_tail_bias_`)
#    & SM120 Native-GQA Gather-KV + Centroid Tail Kernel (`gather_kv_extra_sm120`)
# ===========================================================================


if HAS_TRITON:

    @triton.jit
    def _add_trunc_normal_bias_1d_kernel(
        EB_ptr, J_ptr, JP_ptr, BLKSZ_ptr, MU_ptr, TH_ptr,
        N, nk,
        c_sig_s2, log_alpha, sig2_cap, tn_rho,
        HAS_TH: tl.constexpr, HAS_RHO_Q: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < N
        b = tl.load(EB_ptr + offs, mask=m, other=float("-inf")).to(tl.float32)
        finite = m & (b > -1e30)
        blk = (offs % nk).to(tl.int32)
        bsz = tl.maximum(tl.load(BLKSZ_ptr + blk, mask=finite, other=128).to(tl.float32), 1.0)
        j = tl.maximum(tl.load(J_ptr + offs, mask=finite, other=0.0).to(tl.float32), 0.0)
        sig2 = tl.minimum(c_sig_s2 * j, sig2_cap)
        sig = tl.sqrt(sig2)
        if HAS_RHO_Q:
            jp = tl.maximum(tl.load(JP_ptr + offs, mask=finite, other=0.0).to(tl.float32), 0.0)
            rho = tl.sqrt(tl.minimum(tl.maximum(jp / tl.maximum(j, 1e-8), 0.0), 1.0)) * tn_rho
        else:
            rho = tn_rho
        rem = tl.exp(tl.minimum(b - log_alpha, 16.0))
        p = tl.minimum(tl.maximum(rem / bsz, 1e-6), 1.0)
        is_full = p >= 0.999999
        z_p = tl.extra.cuda.libdevice.normcdfinv(tl.minimum(p, 0.999999))
        if HAS_TH:
            row = offs // nk
            mu_b = tl.load(MU_ptr + offs, mask=finite, other=0.0).to(tl.float32)
            th_r = tl.load(TH_ptr + row, mask=finite, other=1e6).to(tl.float32)
            th_r = tl.minimum(tl.maximum(th_r, -1e6), 1e6)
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
        out = tl.log(bsz) + log_alpha + 0.5 * sig2 + log_phi
        tl.store(EB_ptr + offs, out, mask=finite)

    @triton.jit
    def _add_jensen_aligned_bias_1d_kernel(
        EB_ptr, J_ptr, BLKSZ_ptr, N, nk, j_scale, log_alpha, cap, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < N
        b = tl.load(EB_ptr + offs, mask=m, other=float("-inf")).to(tl.float32)
        finite = m & (b > -1e30)
        blk = (offs % nk).to(tl.int32)
        bsz = tl.maximum(tl.load(BLKSZ_ptr + blk, mask=finite, other=128).to(tl.float32), 1.0)
        j = tl.load(J_ptr + offs, mask=finite, other=0.0).to(tl.float32) * j_scale
        rem_f = tl.minimum(tl.maximum(tl.exp(tl.minimum(b - log_alpha, 16.0)) / bsz, 0.0), 1.0)
        j = j * tl.sqrt(rem_f)
        out = b + tl.minimum(tl.maximum(j, 0.0), cap)
        tl.store(EB_ptr + offs, out, mask=finite)


def _gqa_mm(q_side: Tensor, k_side: Tensor, dtype: torch.dtype) -> Tensor:
    B, Hq, nq, D = q_side.shape
    Hk, nk = k_side.shape[1], k_side.shape[2]
    if Hk == Hq:
        return torch.matmul(q_side.to(dtype), k_side.to(dtype).transpose(-1, -2))
    gqa = Hq // Hk
    return torch.matmul(
        q_side.to(dtype).reshape(B, Hk, gqa * nq, D),
        k_side.to(dtype).transpose(-1, -2),
    ).reshape(B, Hq, nq, nk)


def correct_tail_bias_(
    eb: Tensor,
    q_ex2: Tensor,
    kvar_s: Tensor,
    valid_blk_sz: Tensor,
    scale: float,
    *,
    mode: str = "trunc_normal",
    alpha: float = 1.0,
    tn_c_sig: float = 1.5,
    tn_sig2_cap: float = 8.0,
    jensen_c: float = 1.0,
    jensen_cap: float = 2.5,
    qm: Optional[Tensor] = None,
    k_blk: Optional[Tensor] = None,
    th_raw: Optional[Tensor] = None,
    q_proto_ex2: Optional[Tensor] = None,
    tn_rho: float = 1.0,
) -> None:
    """In-place Bivariate Truncated-Normal MGF (or Jensen) tail log-mass correction on `eb [B, Hq, nq, nk]`."""
    if mode not in ("jensen", "trunc_normal") or not (alpha > 0.0 and math.isfinite(alpha)):
        raise Refused("tail correction needs mode in ('trunc_normal', 'jensen') and positive finite alpha")
    if not (0.0 <= float(tn_rho) <= 1.0 and math.isfinite(float(tn_rho))):
        raise Refused(f"tn_rho must be in [0, 1], got {tn_rho!r}")
    if (
        eb.ndim != 4
        or eb.dtype != torch.float32
        or valid_blk_sz.shape != (eb.shape[-1],)
        or q_ex2.ndim != 4
        or kvar_s.ndim != 4
        or q_ex2.shape[:-1] != eb.shape[:-1]
        or kvar_s.shape[0] != eb.shape[0]
        or kvar_s.shape[2] != eb.shape[-1]
        or kvar_s.shape[3] != q_ex2.shape[-1]
        or kvar_s.shape[1] <= 0
        or eb.shape[1] % kvar_s.shape[1] != 0
        or any(t.device != eb.device for t in (q_ex2, kvar_s, valid_blk_sz))
    ):
        raise Refused("incompatible tail bias, moment or valid size tensors")
    if q_proto_ex2 is not None and (q_proto_ex2.shape != q_ex2.shape or q_proto_ex2.device != eb.device):
        raise Refused("incompatible q_proto_ex2 tensor")
    th_args = (qm is not None, k_blk is not None, th_raw is not None)
    if any(th_args) and not all(th_args):
        raise Refused("qm, k_blk and th_raw must be passed together")
    has_th = all(th_args)
    if has_th:
        assert qm is not None and k_blk is not None and th_raw is not None
        if (
            qm.shape != q_ex2.shape
            or k_blk.ndim != 4
            or k_blk.shape[0] != eb.shape[0]
            or k_blk.shape[2] != eb.shape[-1]
            or k_blk.shape[3] != q_ex2.shape[-1]
            or k_blk.shape[1] <= 0
            or eb.shape[1] % k_blk.shape[1] != 0
            or th_raw.shape != eb.shape[:-1]
            or any(t.device != eb.device for t in (qm, k_blk, th_raw))
        ):
            raise Refused("incompatible qm, k_blk or th_raw tensors")
    if not eb.numel():
        return

    # Stream in 8-head slices when B*Hq*nq*nk > 16M (e.g., 1-GPU 64-head 10s 720p L=229K) to lock workspace <= 3.5 GiB!
    Hq_tot = eb.shape[1]
    Hk_tot = kvar_s.shape[1]
    gqa_tot = Hq_tot // Hk_tot
    if eb.numel() > 16_000_000 and Hq_tot > 8 and (Hq_tot % gqa_tot == 0):
        step_h = max(gqa_tot, (8 // gqa_tot) * gqa_tot)
        for h0 in range(0, Hq_tot, step_h):
            h1 = min(Hq_tot, h0 + step_h)
            kh0, kh1 = h0 // gqa_tot, (h1 + gqa_tot - 1) // gqa_tot
            correct_tail_bias_(
                eb[:, h0:h1],
                q_ex2[:, h0:h1],
                kvar_s[:, kh0:kh1],
                valid_blk_sz,
                scale,
                mode=mode,
                alpha=alpha,
                tn_c_sig=tn_c_sig,
                tn_sig2_cap=tn_sig2_cap,
                jensen_c=jensen_c,
                jensen_cap=jensen_cap,
                qm=(qm[:, h0:h1] if qm is not None else None),
                k_blk=(k_blk[:, kh0:kh1] if (k_blk is not None and k_blk.shape[1] == Hk_tot) else (k_blk[:, h0:h1] if k_blk is not None else None)),
                th_raw=(th_raw[:, h0:h1] if th_raw is not None else None),
                q_proto_ex2=(q_proto_ex2[:, h0:h1] if q_proto_ex2 is not None else None),
                tn_rho=tn_rho,
            )
        return

    valid_blk_sz_c = valid_blk_sz.contiguous()
    j_mm_dtype = torch.float32 if (not eb.is_cuda or kvar_s.dtype == torch.float16) else kvar_s.dtype
    j_raw = _gqa_mm(q_ex2, kvar_s, j_mm_dtype).contiguous()
    has_rho_q = q_proto_ex2 is not None and mode == "trunc_normal"
    jp_raw = _gqa_mm(q_proto_ex2, kvar_s, j_mm_dtype).contiguous() if (has_rho_q and q_proto_ex2 is not None) else None
    mu_blk: Optional[Tensor] = None
    th_c: Optional[Tensor] = None
    if has_th and mode == "trunc_normal" and qm is not None and k_blk is not None and th_raw is not None:
        mm_dtype = torch.float32 if (not eb.is_cuda or k_blk.dtype == torch.float16) else k_blk.dtype
        mu_blk = (_gqa_mm(qm, k_blk, mm_dtype).float() * float(scale)).contiguous()
        th_c = th_raw.to(torch.float32).contiguous()

    nk = eb.shape[-1]
    log_alpha = math.log(alpha)
    if _gpu_triton(eb) and eb.is_contiguous():
        N = eb.numel()
        if mode == "trunc_normal":
            use_th = has_th and mu_blk is not None and th_c is not None
            _add_trunc_normal_bias_1d_kernel[(triton.cdiv(N, 1024),)](
                eb,
                j_raw,
                jp_raw if (has_rho_q and jp_raw is not None) else eb,
                valid_blk_sz_c,
                mu_blk if (use_th and mu_blk is not None) else eb,
                th_c if (use_th and th_c is not None) else eb,
                N,
                nk,
                float(tn_c_sig * scale * scale),
                log_alpha,
                float(tn_sig2_cap),
                float(tn_rho),
                HAS_TH=use_th,
                HAS_RHO_Q=has_rho_q,
                BLOCK=1024,
                num_warps=4,
            )
        else:
            _add_jensen_aligned_bias_1d_kernel[(triton.cdiv(N, 1024),)](
                eb,
                j_raw,
                valid_blk_sz_c,
                N,
                nk,
                float(0.5 * jensen_c * scale * scale),
                log_alpha,
                float(jensen_cap),
                BLOCK=1024,
                num_warps=4,
            )
        return

    # Exact PyTorch CPU / fallback
    fin = torch.isfinite(eb) & (eb > -1e30)
    bsz = valid_blk_sz_c.float().clamp(min=1.0).view(1, 1, 1, nk)
    rem = torch.where(fin, torch.exp((eb - log_alpha).clamp(max=16.0)), torch.zeros_like(eb))
    p = (rem / bsz).clamp(1e-6, 1.0)
    if mode == "trunc_normal":
        j_cl = j_raw.float().clamp(min=0.0)
        sig2 = (tn_c_sig * (scale * scale) * j_cl).clamp(max=tn_sig2_cap)
        sig = sig2.sqrt()
        if has_rho_q and jp_raw is not None:
            rho = (jp_raw.float().clamp(min=0.0) / j_cl.clamp(min=1e-8)).clamp(0.0, 1.0).sqrt() * float(tn_rho)
        else:
            rho = torch.tensor(float(tn_rho), dtype=torch.float32, device=eb.device)
        is_full = p >= 0.999999
        z_p = math.sqrt(2.0) * torch.erfinv((2.0 * p.clamp(max=0.999999) - 1.0).clamp(-0.999999, 0.999999))
        if has_th and mu_blk is not None and th_c is not None:
            z_th = (th_c.unsqueeze(-1) - mu_blk) / sig.clamp(min=1e-6)
            z = torch.where(is_full, z_th, torch.minimum(z_p, z_th))
        else:
            z = z_p
        x = z - rho * sig
        c = torch.special.ndtr(x.clamp(min=-5.0)).clamp(min=1e-30)
        lp_exact = torch.log(c)
        lp_asymp = -0.5 * x * x - torch.log((-x).clamp(min=1.0)) - 0.5 * math.log(2.0 * math.pi)
        lp = torch.where(x > -5.0, lp_exact, lp_asymp)
        if not has_th:
            lp = torch.where(is_full, torch.zeros_like(p), lp)
        eb.copy_(torch.where(fin, torch.log(bsz) + log_alpha + 0.5 * sig2 + lp, eb))
    else:
        jt = torch.where(fin, 0.5 * jensen_c * (scale * scale) * j_raw.float() * p.sqrt(), torch.zeros_like(eb)).clamp(
            0.0, jensen_cap
        )
        eb.copy_(torch.where(fin, eb + jt, eb))


if HAS_TRITON:

    @triton.jit
    def _gather_kv_extra_sm120_1d_kernel(
        QP_ptr, KP_ptr, VP_ptr,
        QP_FP8_ptr, QP_SC_ptr, KP_FP8_ptr, KP_SC_ptr,
        SEL_IDX_ptr, SEL_CNT_ptr, BLKSZ_ptr,
        KMEAN_ptr, VMEAN_ptr, TAIL_BIAS_ptr,
        WORK_ORDER_ptr, PERM_Q_PAD_ptr, SINKS_ptr,
        OUT_ptr, LSE_ptr,
        Lpad_q, L_out, nq, nk, max_sel_k, Hq, Hk, qk_scale_log2,
        sq_b, sq_l, sq_h,
        sk_b, sk_l, sk_h,
        sv_b, sv_l, sv_h,
        so_b, so_l, so_h,
        sl_b, sl_h, sl_l,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr,
        GQA: tl.constexpr, USE_FP8_MAIN: tl.constexpr,
        HAS_TAIL: tl.constexpr, HAS_LPT: tl.constexpr,
        HAS_OUT_PERM: tl.constexpr, HAS_SINKS: tl.constexpr,
    ):
        """1D-grid SM120 Native-GQA Block-Gather Attention + Fused Bivariate-TN Centroid Tail + Base-e LSE (`48 KB` SMEM)."""
        pid = tl.program_id(0).to(tl.int64)
        SUB_TILES_Q: tl.constexpr = BLOCK_Q // BM
        work_idx = pid // SUB_TILES_Q
        sub_q = pid % SUB_TILES_Q
        if HAS_LPT:
            qb_flat = tl.load(WORK_ORDER_ptr + work_idx).to(tl.int64)
        else:
            qb_flat = work_idx

        qb = qb_flat % nq
        bh = qb_flat // nq
        b = bh // Hq
        h = bh % Hq
        kv_h = h // GQA
        kv_bh = b * Hk + kv_h

        rm = (qb * BLOCK_Q + sub_q * BM + tl.arange(0, BM)).to(tl.int64)
        rd = tl.arange(0, D).to(tl.int64)
        m_q = rm < Lpad_q
        if HAS_OUT_PERM:
            dst_row = tl.load(PERM_Q_PAD_ptr + bh * tl.cast(Lpad_q, tl.int64) + rm, mask=m_q, other=-1)
            valid_q_row = m_q & (dst_row >= 0) & (dst_row < L_out)
        else:
            dst_row = rm.to(tl.int32)
            valid_q_row = m_q & (rm < L_out)

        if tl.sum(valid_q_row.to(tl.int32), axis=0) == 0:
            return

        q_bf16 = tl.load(
            QP_ptr + b * tl.cast(sq_b, tl.int64) + rm[:, None] * tl.cast(sq_l, tl.int64) + h * tl.cast(sq_h, tl.int64) + rd[None, :],
            mask=valid_q_row[:, None], other=0.0,
        )
        if USE_FP8_MAIN:
            q_fp8 = tl.load(
                QP_FP8_ptr + (bh * tl.cast(Lpad_q, tl.int64) + rm[:, None]) * D + rd[None, :],
                mask=valid_q_row[:, None], other=0.0,
            )
            q_sc_log2 = tl.load(QP_SC_ptr + bh * tl.cast(Lpad_q, tl.int64) + rm, mask=valid_q_row, other=0.0) * qk_scale_log2

        m_i = tl.full([BM], -1e30, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        n_sel = tl.load(SEL_CNT_ptr + qb_flat).to(tl.int32)
        sel_base = SEL_IDX_ptr + qb_flat * tl.cast(max_sel_k, tl.int64)
        k_base = KP_ptr + b * tl.cast(sk_b, tl.int64) + kv_h * tl.cast(sk_h, tl.int64)
        v_base = VP_ptr + b * tl.cast(sv_b, tl.int64) + kv_h * tl.cast(sv_h, tl.int64)
        skl64 = tl.cast(sk_l, tl.int64)
        svl64 = tl.cast(sv_l, tl.int64)

        N_SUB_K: tl.constexpr = BLOCK_K // BN
        for s_i in range(0, n_sel):
            kb = tl.load(sel_base + s_i).to(tl.int64)
            if kb >= 0:
                bsz = tl.load(BLKSZ_ptr + kb).to(tl.int32)
                for sk_sub in tl.static_range(0, N_SUB_K):
                    loc_k = sk_sub * BN + tl.arange(0, BN)
                    valid_k = loc_k < bsz
                    rk = kb * BLOCK_K + loc_k.to(tl.int64)
                    if USE_FP8_MAIN:
                        k_fp8 = tl.load(
                            KP_FP8_ptr + (kv_bh * (tl.cast(nk, tl.int64) * BLOCK_K) + rk[:, None]) * D + rd[None, :],
                            mask=valid_k[:, None], other=0.0,
                        )
                        k_sc = tl.load(KP_SC_ptr + kv_bh * tl.cast(nk, tl.int64) + kb)
                        raw_s = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32)
                        s = raw_s * (q_sc_log2[:, None] * k_sc)
                    else:
                        k_tile = tl.load(k_base + rk[:, None] * skl64 + rd[None, :], mask=valid_k[:, None], other=0.0)
                        s = tl.dot(q_bf16, tl.trans(k_tile), out_dtype=tl.float32) * qk_scale_log2
                    s = tl.where(valid_k[None, :], s, float("-inf"))
                    m_new = tl.maximum(m_i, tl.max(s, axis=1))
                    alpha = tl.exp2(m_i - m_new)
                    p = tl.exp2(s - m_new[:, None])
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    v_tile = tl.load(v_base + rk[:, None] * svl64 + rd[None, :], mask=valid_k[:, None], other=0.0)
                    acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
                    m_i = m_new

        if HAS_TAIL:
            km_base = KMEAN_ptr + kv_bh * (tl.cast(nk, tl.int64) * D)
            vm_base = VMEAN_ptr + kv_bh * (tl.cast(nk, tl.int64) * D)
            tb_base = TAIL_BIAS_ptr + qb_flat * tl.cast(nk, tl.int64)
            for c0 in range(0, nk, BN):
                cn = (c0 + tl.arange(0, BN)).to(tl.int64)
                ok_c = cn < nk
                tb_nat = tl.load(tb_base + cn, mask=ok_c, other=float("-inf")).to(tl.float32)
                active_c = ok_c & (tb_nat > -1e30)
                if tl.sum(active_c.to(tl.int32), axis=0) > 0:
                    kc = tl.load(km_base + cn[:, None] * D + rd[None, :], mask=active_c[:, None], other=0.0).to(q_bf16.dtype)
                    vc = tl.load(vm_base + cn[:, None] * D + rd[None, :], mask=active_c[:, None], other=0.0).to(q_bf16.dtype)
                    sc_t = tl.dot(q_bf16, tl.trans(kc), out_dtype=tl.float32) * qk_scale_log2 + tb_nat[None, :] * 1.4426950408889634
                    sc_t = tl.where(active_c[None, :], sc_t, float("-inf"))
                    m_new = tl.maximum(m_i, tl.max(sc_t, axis=1))
                    alpha = tl.exp2(m_i - m_new)
                    p = tl.exp2(sc_t - m_new[:, None])
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None] + tl.dot(p.to(vc.dtype), vc, out_dtype=tl.float32)
                    m_i = m_new

        empty_row = (l_i <= 0.0) | (m_i <= -1e29)
        o_val = tl.where(empty_row[:, None], 0.0, acc / tl.maximum(l_i[:, None], 1e-30))
        lse_nat = tl.where(empty_row, float("-inf"), (m_i + tl.log2(tl.maximum(l_i, 1e-30))) * 0.6931471805599453)

        if HAS_SINKS:
            sink_h = tl.load(SINKS_ptr + h).to(tl.float32)
            w_sink = tl.where(empty_row, 0.0, tl.sigmoid(lse_nat - sink_h))
            o_val = o_val * w_sink[:, None]

        dst64 = tl.where(valid_q_row, dst_row, 0).to(tl.int64)
        tl.store(
            OUT_ptr + b * tl.cast(so_b, tl.int64) + dst64[:, None] * tl.cast(so_l, tl.int64) + h * tl.cast(so_h, tl.int64) + rd[None, :],
            o_val.to(OUT_ptr.dtype.element_ty),
            mask=valid_q_row[:, None],
        )
        tl.store(
            LSE_ptr + b * tl.cast(sl_b, tl.int64) + h * tl.cast(sl_h, tl.int64) + dst64 * tl.cast(sl_l, tl.int64),
            lse_nat,
            mask=valid_q_row,
        )


def gather_kv_extra_sm120_dispatch(
    qp: Tensor,                       # [B, Lpad_q, Hq, D]
    kp: Tensor,                       # [B, Lpad_k, Hk, D]
    vp: Tensor,                       # [B, Lpad_k, Hk, D]
    sel_block_idx: Tensor,            # [B, Hq, nq, max_sel_k] int32
    sel_block_cnt: Tensor,            # [B, Hq, nq] int32
    k_mean: Optional[Tensor],         # [B, Hk, nk, D] fp32/bf16
    v_mean: Optional[Tensor],         # [B, Hk, nk, D] fp32/bf16
    tail_log_bias: Optional[Tensor],  # [B, Hq, nq, nk] fp32 (natural log)
    scale: float,
    *,
    valid_blk_sz: Optional[Tensor] = None,
    block_k: int = 128,
    main_precision: str = "bf16",
    head_lpt: bool = True,
    perm_q_pad: Optional[Tensor] = None,   # [B, Hq, Lpad_q] int32 mapping padded Q row -> original valid Q row
    valid_q_len: Optional[int] = None,
    out_len: Optional[int] = None,
    out_buf: Optional[Tensor] = None,
    lse_buf: Optional[Tensor] = None,
    sinks: Optional[Tensor] = None,
    gate: Optional[Tensor] = None,
    kp_fp8: Optional[Tensor] = None,
    kp_fp8_scale: Optional[Tensor] = None,
    use_w6: bool = True,
) -> tuple[Tensor, Tensor]:
    """Execute SM120 Native-GQA Sparse Block-Gather + Bivariate-TN Centroid Tail, returning `(out, base_e_lse)`."""
    B, Lpad_q, Hq, D = qp.shape
    _, Lpad_k, Hk, _ = kp.shape
    gqa = Hq // Hk
    nq = Lpad_q // 128
    nk = Lpad_k // block_k
    L_out = int(out_len) if out_len is not None else Lpad_q
    dev = qp.device

    if valid_blk_sz is None:
        valid_blk_sz = torch.full((nk,), block_k, dtype=torch.int32, device=dev)

    # Try sibling Worker 6 kernel first (`out_inv_perm=perm_q_pad` scatters directly in-kernel with zero extra copy!)
    if (
        use_w6
        and _w6_kernels is not None
        and hasattr(_w6_kernels, "gather_kv_extra_sm120")
        and qp.is_cuda
        and out_buf is None
    ):
        try:
            ws = _get_w6_workspace(dev)
            res = _w6_kernels.gather_kv_extra_sm120(
                qp,
                kp,
                vp,
                sel_block_idx,
                sel_block_cnt,
                k_mean,
                v_mean,
                tail_log_bias,
                scale,
                block_k=block_k,
                main_precision=main_precision,
                head_lpt=head_lpt,
                out_inv_perm=perm_q_pad,
                sinks=sinks,
                gate=gate,
                valid_q_len=valid_q_len,
                valid_k_blk_sz=valid_blk_sz,
                out_len=L_out,
                kp_fp8=kp_fp8,
                kp_fp8_scale=kp_fp8_scale,
                workspace=ws,
            )
            if isinstance(res, tuple) and len(res) == 2:
                w6_o, w6_lse = res
                if w6_o.shape == (B, L_out, Hq, D) and w6_lse.shape == (B, Hq, L_out):
                    return w6_o.to(qp.dtype), w6_lse
        except Exception:
            pass

    out = out_buf if out_buf is not None else torch.zeros((B, L_out, Hq, D), dtype=qp.dtype, device=dev)
    lse = lse_buf if lse_buf is not None else torch.full((B, Hq, L_out), float("-inf"), dtype=torch.float32, device=dev)

    has_tail = tail_log_bias is not None and k_mean is not None and v_mean is not None
    use_fp8_main = (main_precision == "fp8") and qp.is_cuda and _has_fp8_dtype()

    if (
        _gpu_triton(qp)
        and (D & (D - 1)) == 0
        and block_k in (64, 128)
        and qp.stride(-1) == 1
        and kp.stride(-1) == 1
        and vp.stride(-1) == 1
        and nq > 0
        and nk > 0
    ):
        BM = 64
        BN = 64
        sub_tiles_q = 128 // BM
        total_work = B * Hq * nq
        if head_lpt and total_work > 1:
            work_order = torch.argsort(sel_block_cnt.reshape(-1), descending=True, stable=True).to(torch.int32).contiguous()
        else:
            work_order = sel_block_cnt.reshape(-1)

        if use_fp8_main:
            qp_hm = qp.transpose(1, 2).contiguous()  # [B, Hq, Lpad_q, D]
            qp_fp8, qp_sc = fp8_row_quant(qp_hm)
            kp_blk = kp.transpose(1, 2).reshape(B, Hk, nk, block_k * D)
            kp_fp8_flat, kp_sc = fp8_row_quant(kp_blk)
            kp_fp8 = kp_fp8_flat.view(B, Hk, nk * block_k, D).contiguous()
        else:
            qp_fp8 = qp
            qp_sc = lse
            kp_fp8 = kp
            kp_sc = lse

        km_arg = k_mean.contiguous() if (has_tail and k_mean is not None) else qp
        vm_arg = v_mean.contiguous() if (has_tail and v_mean is not None) else vp
        tb_arg = tail_log_bias.contiguous() if (has_tail and tail_log_bias is not None) else lse
        pq_arg = perm_q_pad.contiguous() if perm_q_pad is not None else sel_block_cnt
        sk_arg = sinks.float().contiguous() if sinks is not None else lse

        _gather_kv_extra_sm120_1d_kernel[(total_work * sub_tiles_q,)](
            qp, kp, vp,
            qp_fp8, qp_sc, kp_fp8, kp_sc,
            sel_block_idx.contiguous(), sel_block_cnt.contiguous(), valid_blk_sz.contiguous(),
            km_arg, vm_arg, tb_arg,
            work_order, pq_arg, sk_arg,
            out, lse,
            Lpad_q, L_out, nq, nk, sel_block_idx.shape[-1], Hq, Hk, float(scale * _LOG2E),
            qp.stride(0), qp.stride(1), qp.stride(2),
            kp.stride(0), kp.stride(1), kp.stride(2),
            vp.stride(0), vp.stride(1), vp.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            BLOCK_Q=128, BLOCK_K=block_k, BM=BM, BN=BN, D=D,
            GQA=gqa, USE_FP8_MAIN=use_fp8_main,
            HAS_TAIL=has_tail, HAS_LPT=(head_lpt and total_work > 1),
            HAS_OUT_PERM=(perm_q_pad is not None), HAS_SINKS=(sinks is not None),
            num_warps=4, num_stages=2,
        )
        if gate is not None:
            out.copy_((out.float() * torch.sigmoid(gate.float()).view(B, L_out, Hq, 1)).to(out.dtype))
        return out, lse

    # Exact PyTorch CPU / fallback reference (native GQA, chunked per Q-block, zero O(L^2) allocation!)
    kp_blks = kp.permute(0, 2, 1, 3).reshape(B, Hk, nk, block_k, D).float()
    vp_blks = vp.permute(0, 2, 1, 3).reshape(B, Hk, nk, block_k, D).float()
    slot_ar = torch.arange(block_k, device=dev).view(1, nk, block_k)
    blk_valid_tok = slot_ar < valid_blk_sz.view(1, nk, 1)  # [1, nk, block_k]

    for bi in range(B):
        for hi in range(Hq):
            kv_h = hi // gqa
            for qb in range(nq):
                r0, r1 = qb * 128, (qb + 1) * 128
                q_sub = qp[bi, r0:r1, hi, :].float()  # [128, D]
                if perm_q_pad is not None:
                    dst_r = perm_q_pad[bi, hi, r0:r1]
                    v_row = (dst_r >= 0) & (dst_r < L_out)
                else:
                    dst_r = torch.arange(r0, r1, device=dev, dtype=torch.int32)
                    v_row = dst_r < L_out
                if not bool(v_row.any().item()):
                    continue

                cnt_sel = int(sel_block_cnt[bi, hi, qb].item())
                k_sel_ids = sel_block_idx[bi, hi, qb, :cnt_sel]
                k_sel_ids = k_sel_ids[k_sel_ids >= 0].long()

                logits_parts: list[Tensor] = []
                vals_parts: list[Tensor] = []
                if k_sel_ids.numel() > 0:
                    kb_sel = kp_blks[bi, kv_h, k_sel_ids].reshape(-1, D)  # [C*block_k, D]
                    vb_sel = vp_blks[bi, kv_h, k_sel_ids].reshape(-1, D)
                    vm_sel = blk_valid_tok[0, k_sel_ids].reshape(-1)
                    sc_exact = (q_sub @ kb_sel.t()) * float(scale)
                    sc_exact.masked_fill_(~vm_sel.unsqueeze(0), float("-inf"))
                    logits_parts.append(sc_exact)
                    vals_parts.append(vb_sel)

                if has_tail and tail_log_bias is not None and k_mean is not None and v_mean is not None:
                    tb_row = tail_log_bias[bi, hi, qb]  # [nk]
                    fin_c = torch.isfinite(tb_row) & (tb_row > -1e30)
                    if bool(fin_c.any().item()):
                        kc_u = k_mean[bi, kv_h, fin_c].float()
                        vc_u = v_mean[bi, kv_h, fin_c].float()
                        tb_u = tb_row[fin_c].float()
                        sc_tail = (q_sub @ kc_u.t()) * float(scale) + tb_u.unsqueeze(0)
                        logits_parts.append(sc_tail)
                        vals_parts.append(vc_u)

                if not logits_parts:
                    continue
                all_logits = torch.cat(logits_parts, dim=-1)
                all_vals = torch.cat(vals_parts, dim=0)
                row_lse = torch.logsumexp(all_logits, dim=-1)  # [128]
                safe_lse = torch.where(torch.isfinite(row_lse), row_lse, torch.zeros_like(row_lse))
                probs = torch.exp(all_logits - safe_lse.unsqueeze(-1))
                row_o = probs @ all_vals  # [128, D]
                if sinks is not None:
                    w_s = torch.sigmoid(row_lse - float(sinks[hi].item()))
                    row_o = row_o * w_s.unsqueeze(-1)

                dst_valid = dst_r[v_row].long()
                out[bi, dst_valid, hi, :] = row_o[v_row].to(out.dtype)
                lse[bi, hi, dst_valid] = row_lse[v_row]

    if gate is not None:
        out = (out.float() * torch.sigmoid(gate.float()).view(B, L_out, Hq, 1)).to(out.dtype)
    return out, lse


# ===========================================================================
# 5. L4 Dual-PCIe 8:1 GQA KV-Only Exchange (`allgather_kv_bf16/fp8`, `ring_kv`)
# ===========================================================================


def allgather_kv_bf16(
    k_local: Tensor,
    v_local: Tensor,
    group: Optional[dist.ProcessGroup] = None,
    *,
    use_w6: bool = True,
) -> tuple[Tensor, Tensor]:
    """Coalesced 8:1 GQA KV-only BF16 AllGather (`16` heads vs `144` heads in Ulysses = 9x less PCIe bytes!)."""
    if not dist.is_initialized():
        return k_local, v_local
    ws = dist.get_world_size(group)
    if ws <= 1:
        return k_local, v_local

    if use_w6 and _w6_l4 is not None and hasattr(_w6_l4, "allgather_kv_bf16"):
        try:
            res = _w6_l4.allgather_kv_bf16(k_local, v_local, group=group) if "group" in inspect.signature(_w6_l4.allgather_kv_bf16).parameters else _w6_l4.allgather_kv_bf16(k_local, v_local)
            if isinstance(res, tuple) and len(res) == 2:
                return res
        except Exception:
            pass

    rows, G, D = k_local.shape
    packed_loc = torch.stack([k_local, v_local], dim=1).contiguous()  # [rows, 2, G, D]
    packed_all = torch.empty((ws * rows, 2, G, D), dtype=k_local.dtype, device=k_local.device)
    dist.all_gather_into_tensor(packed_all, packed_loc, group=group)
    return packed_all[:, 0], packed_all[:, 1]


def allgather_kv_fp8(
    k_local: Tensor,
    v_local: Tensor,
    group: Optional[dist.ProcessGroup] = None,
    *,
    use_w6: bool = True,
) -> tuple[Tensor, Tensor]:
    """FP8 E4M3 compressed 8:1 GQA KV-only AllGather (~17.3x less PCIe bytes vs BF16 Ulysses!)."""
    if not dist.is_initialized():
        return k_local, v_local
    ws = dist.get_world_size(group)
    if ws <= 1:
        return k_local, v_local

    if use_w6 and _w6_l4 is not None and hasattr(_w6_l4, "allgather_kv_fp8"):
        try:
            res = _w6_l4.allgather_kv_fp8(k_local, v_local, group=group) if "group" in inspect.signature(_w6_l4.allgather_kv_fp8).parameters else _w6_l4.allgather_kv_fp8(k_local, v_local)
            if isinstance(res, tuple) and len(res) == 2:
                return res
        except Exception:
            pass

    if (
        use_w6
        and _w6_l4 is not None
        and hasattr(_w6_l4, "quantize_kv_fp8_packet")
        and hasattr(_w6_l4, "dequantize_kv_fp8_packet")
        and k_local.is_cuda
    ):
        try:
            rows, G, D = k_local.shape
            kv_cat = torch.cat([k_local, v_local], dim=1).to(torch.bfloat16).contiguous()
            pkt_loc = _w6_l4.quantize_kv_fp8_packet(kv_cat, scale_dtype="fp16")
            pkt_all = torch.empty((ws * rows, pkt_loc.shape[1]), dtype=torch.uint8, device=k_local.device)
            dist.all_gather_into_tensor(pkt_all, pkt_loc, group=group)
            kv_deq = _w6_l4.dequantize_kv_fp8_packet(pkt_all, num_heads_kv=G, head_dim=D, scale_dtype="fp16").to(k_local.dtype)
            return kv_deq[:, :G], kv_deq[:, G:]
        except Exception:
            pass

    if not (k_local.is_cuda and _has_fp8_dtype()):
        return allgather_kv_bf16(k_local, v_local, group=group, use_w6=False)

    rows, G, D = k_local.shape
    dev = k_local.device
    kv_f = torch.stack([k_local, v_local], dim=1).float()  # [rows, 2, G, D]
    sc_loc = (kv_f.abs().amax(dim=-1) * (1.0 / FP8_MAX)).clamp_min(1e-12).to(torch.float16).contiguous()  # [rows, 2, G]
    q_loc = (kv_f / sc_loc.float().unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    # Pack `[rows, 2, G, D]` uint8 + `[rows, 2, G, 2]` uint8 scales into 1 single AllGather collective!
    payload_loc = torch.cat([q_loc, sc_loc.view(torch.uint8).reshape(rows, 2, G, 2)], dim=-1).contiguous()
    payload_all = torch.empty((ws * rows, 2, G, D + 2), dtype=torch.uint8, device=dev)
    dist.all_gather_into_tensor(payload_all, payload_loc, group=group)

    q_all = payload_all[..., :D].contiguous().view(torch.float8_e4m3fn).to(k_local.dtype)
    sc_all = payload_all[..., D:].contiguous().view(torch.float16).to(k_local.dtype).unsqueeze(-1)
    kv_all = q_all * sc_all
    return kv_all[:, 0], kv_all[:, 1]


def ring_kv_exchange(
    q_valid: Tensor,   # [1, Lq_loc, Hq, D]
    k_local: Tensor,   # [rows_loc, G, D]
    v_local: Tensor,   # [rows_loc, G, D]
    total_valid: int,
    hop_attn_fn: Any,  # (q_valid, k_hop_valid [1, Lk_hop, G, D], v_hop_valid [1, Lk_hop, G, D], src_rank, src_start) -> (out, base_e_lse)
    *,
    sinks: Optional[Tensor] = None,
    comm_stream: Optional[torch.cuda.Stream] = None,
    group: Optional[dist.ProcessGroup] = None,
) -> tuple[Tensor, Tensor]:
    """Dual-stream overlapped 8:1 GQA Ring-KV pipeline with exact FP32 `logaddexp` online LSE merging across hops."""
    ws = dist.get_world_size(group) if dist.is_initialized() else 1
    rk = dist.get_rank(group) if dist.is_initialized() else 0
    rows_loc, G, D = k_local.shape
    _, Lq_loc, Hq, _ = q_valid.shape
    dev = q_valid.device

    if ws <= 1 or Lq_loc == 0:
        vk = max(0, min(rows_loc, total_valid))
        o, lse = hop_attn_fn(q_valid, k_local[:vk].unsqueeze(0), v_local[:vk].unsqueeze(0), 0, 0)
        if sinks is not None:
            w = torch.sigmoid(lse.float() - sinks.float().view(1, Hq, 1)).transpose(1, 2).unsqueeze(-1)
            o = (o.float() * w).to(o.dtype)
        return o, lse

    curr_kv = torch.stack([k_local, v_local], dim=0).contiguous()  # [2, rows_loc, G, D]
    next_kv = torch.empty_like(curr_kv)
    send_to = (rk + 1) % ws
    recv_from = (rk - 1) % ws
    use_stream = q_valid.is_cuda and comm_stream is not None
    compute_stream = torch.cuda.current_stream(dev) if q_valid.is_cuda else None

    out_acc = torch.zeros((1, Lq_loc, Hq, D), dtype=torch.float32, device=dev)
    lse_acc = torch.full((1, Hq, Lq_loc), float("-inf"), dtype=torch.float32, device=dev)

    for hop in range(ws):
        src_rank = (rk - hop) % ws
        src_start = src_rank * rows_loc
        valid_k_hop = max(0, min(rows_loc, total_valid - src_start))

        reqs = []
        if hop < ws - 1:
            ops = [
                dist.P2POp(dist.isend, curr_kv, send_to, group=group),
                dist.P2POp(dist.irecv, next_kv, recv_from, group=group),
            ]
            if use_stream and comm_stream is not None and compute_stream is not None:
                comm_stream.wait_stream(compute_stream)
                with torch.cuda.stream(comm_stream):
                    reqs = dist.batch_isend_irecv(ops)
            else:
                reqs = dist.batch_isend_irecv(ops)

        if valid_k_hop > 0:
            kh_v = curr_kv[0, :valid_k_hop].unsqueeze(0)
            vh_v = curr_kv[1, :valid_k_hop].unsqueeze(0)
            o_hop, lse_hop = hop_attn_fn(q_valid, kh_v, vh_v, src_rank, src_start)
            lse_hop_f = lse_hop.float()
            lse_new = torch.logaddexp(lse_acc, lse_hop_f)
            safe_new = torch.where(torch.isfinite(lse_new), lse_new, torch.zeros_like(lse_new))
            w_old = torch.exp(lse_acc - safe_new).transpose(1, 2).unsqueeze(-1)
            w_hop = torch.exp(lse_hop_f - safe_new).transpose(1, 2).unsqueeze(-1)
            out_acc = w_old * out_acc + w_hop * o_hop.float()
            lse_acc = lse_new

        if reqs:
            for rq in reqs:
                rq.wait()
            if use_stream and comm_stream is not None and compute_stream is not None:
                compute_stream.wait_stream(comm_stream)
            curr_kv, next_kv = next_kv, curr_kv

    if sinks is not None:
        w_s = torch.sigmoid(lse_acc - sinks.float().view(1, Hq, 1)).transpose(1, 2).unsqueeze(-1)
        out_acc = out_acc * w_s
    return out_acc.to(q_valid.dtype), lse_acc


# ===========================================================================
# 6. `SparseConfig`, Dense Reference Helpers, `SM120SparseEngine`, & MAGI-2 Hooks
# ===========================================================================


@dataclass
class SparseConfig:
    """JSON-serializable configuration for SM120 MAGI-2 Sparse Attention."""

    density: float = 0.25
    # L4 PCIe Topology: "ulysses", "allgather_kv_bf16", "allgather_kv_fp8", "ring_kv", or comm_mode="none" (1-GPU)
    l4_mode: str = "allgather_kv_bf16"
    comm_mode: str = "auto"
    # L3 Kernel Precision: "bf16" or "fp8"
    main_precision: str = "bf16"
    subq_fp8: bool = True
    head_lpt: bool = True
    block_k: int = 128
    # L1 Partition
    partition_mode: str = "cov_kmeans"  # "cov_kmeans" or "fixed_bsa"
    k_q_clusters: int = 512
    k_k_clusters: int = 512
    km_cold_iters: int = 10
    km_warm_iters: int = 1
    km_update_every: int = 2
    km_warm_sub_iters: int = 1
    cache_cov_on_reuse: bool = True
    # L1 Selection & Routing
    subq_mode: str = "pc"
    pc_iters: int = 1
    gqa_shared_routing: bool | str = False  # False, True ("group"), or "perm_only"
    kkt_global: bool = True
    kkt_cross_head: bool = True
    kkt_cross_vnorm: bool = True
    d_head_min: float = 0.18
    d_cap_max: float = 0.85
    beta_kbias: float = 0.0
    # L1 Tail Compensation & Modality Guard
    tail_mode: str = "trunc_normal"  # "trunc_normal", "raw", "jensen", "none"
    tail_alpha: float = 1.0
    tn_c_sig: float = 1.5
    tn_bivar: bool = True
    tn_rho: float = 1.0
    dense_non_video: bool = True
    # Open-L2 Budget Schedule
    open_l2: bool = True
    num_steps: int = 16
    num_layers: int = 40
    dense_steps: int = 2
    dense_layers: tuple[int, ...] = (0, 39)
    protect_boundary_layers: bool = True
    step_cache_mode: str = "auto"
    layer_factors: Optional[tuple[float, ...]] = None
    step_factors: Optional[tuple[float, ...]] = None
    d_sched_min: float = 0.04
    d_sched_max: float = 0.96
    # Single-Card 1xPRO 6000 PCIe Weight-DMA Overlap Floor
    t_dma_ms: float = 0.0
    t_dense_attn_ms: float = 0.0
    t_overhead_ms: float = 0.0
    t_non_attn_ms: float = 0.0
    # Sibling Worker 6 dispatch toggle
    use_w6_kernels: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < float(self.density) <= 1.0):
            raise Refused(f"SparseConfig: density must be in (0, 1], got {self.density}")
        if self.l4_mode not in ("ulysses", "allgather_kv_bf16", "allgather_kv_fp8", "ring_kv"):
            raise Refused(f"SparseConfig: unsupported l4_mode={self.l4_mode!r}")
        if self.main_precision not in ("bf16", "fp8"):
            raise Refused(f"SparseConfig: main_precision must be 'bf16' or 'fp8', got {self.main_precision!r}")
        if self.partition_mode not in ("cov_kmeans", "fixed_bsa"):
            raise Refused(f"SparseConfig: partition_mode must be 'cov_kmeans' or 'fixed_bsa', got {self.partition_mode!r}")
        if self.tail_mode not in ("trunc_normal", "raw", "jensen", "none"):
            raise Refused(f"SparseConfig: unsupported tail_mode={self.tail_mode!r}")
        if not (0.0 <= float(self.d_head_min) < float(self.d_cap_max) <= 1.0):
            raise Refused(f"SparseConfig: require 0 <= d_head_min ({self.d_head_min}) < d_cap_max ({self.d_cap_max}) <= 1")
        if isinstance(self.dense_layers, list):
            self.dense_layers = tuple(int(x) for x in self.dense_layers)
        if isinstance(self.layer_factors, list):
            self.layer_factors = tuple(float(x) for x in self.layer_factors)
        if isinstance(self.step_factors, list):
            self.step_factors = tuple(float(x) for x in self.step_factors)

    @property
    def handles_dist(self) -> bool:
        if self.comm_mode == "none":
            return False
        return self.l4_mode in ("allgather_kv_bf16", "allgather_kv_fp8", "ring_kv")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SparseConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


def _find_bf16_mods() -> list[Any]:
    bm = sys.modules.get("inference.backends.pro6000.sm120_bf16")
    return [bm] if bm is not None else []


def _find_w2_mod() -> Any:
    return sys.modules.get("inference.backends.pro6000.sm120_attn_mhc")


def _get_w2_lse_mult(w2_mod: Any) -> float:
    return float(getattr(w2_mod, "_SM120_LSE_MULT", getattr(w2_mod, "_W2_LSE_MULT", 1.0)))


def run_dense_raw_attn_lse(qv: Tensor, kv: Tensor, vv: Tensor) -> tuple[Tensor, Tensor]:
    """Zero-`S_dmask` exact dense GQA `(out [B, Lq, Hq, D], base_e_lse [B, Hq, Lq] fp32)` on CUDA (SM120) or CPU."""
    B, Lq, Hq, D = qv.shape
    Lk, Hk = kv.shape[1], kv.shape[2]
    scale = D ** -0.5
    if Lq == 0 or Lk == 0:
        return (
            torch.zeros((B, Lq, Hq, D), dtype=qv.dtype, device=qv.device),
            torch.full((B, Hq, Lq), float("-inf"), dtype=torch.float32, device=qv.device),
        )

    if qv.is_cuda:
        try:
            w2_mod = _find_w2_mod()
            if w2_mod is not None:
                bf16_list = _find_bf16_mods()
                backend = (
                    w2_mod.w2_select_attn_backend(qv.device, bf16_list[0])
                    if bf16_list
                    else w2_mod.w2_select_attn_backend(qv.device)
                )
                if backend != "upstream":
                    orig_fn = getattr(w2_mod, "_SPARSE_ORIG_W2_RAW_LSE", w2_mod.w2_run_raw_attn_lse)
                    out, raw_lse = orig_fn(qv, kv, vv, backend)
                    mult = _get_w2_lse_mult(w2_mod)
                    lse_nat = raw_lse.float() * mult if mult != 1.0 else raw_lse.float()
                    return out, lse_nat.reshape(B, Hq, Lq)
        except Exception:
            pass

        q_t = qv.transpose(1, 2)
        k_t = kv.transpose(1, 2)
        v_t = vv.transpose(1, 2)
        if Hk != Hq:
            rep = Hq // Hk
            k_t = k_t.expand(B, Hq, Lk, D) if Hk == 1 else k_t.repeat_interleave(rep, dim=1)
            v_t = v_t.expand(B, Hq, Lk, D) if Hk == 1 else v_t.repeat_interleave(rep, dim=1)
        for op_name in ("_scaled_dot_product_cudnn_attention", "_scaled_dot_product_flash_attention"):
            op = getattr(torch.ops.aten, op_name, None)
            if op is None:
                continue
            try:
                if op_name == "_scaled_dot_product_cudnn_attention":
                    out_t, lse = op(q_t.contiguous(), k_t.contiguous(), v_t.contiguous(), None, True, 0.0, False, False, scale=scale)[:2]
                else:
                    out_t, lse = op(q_t.contiguous(), k_t.contiguous(), v_t.contiguous(), 0.0, False, False, scale=scale)[:2]
                return out_t.transpose(1, 2), lse.float().reshape(B, Hq, Lq)
            except Exception:
                continue

    # Chunked exact FP32 GQA reference (zero O(L^2) global allocation, bit-exact natural-log LSE on CPU & CUDA!)
    gqa = Hq // Hk
    qf = qv.transpose(1, 2).float()  # [B, Hq, Lq, D]
    kf = kv.transpose(1, 2).float()  # [B, Hk, Lk, D]
    vf = vv.transpose(1, 2).float()  # [B, Hk, Lk, D]
    out_f = torch.empty((B, Hq, Lq, D), dtype=torch.float32, device=qv.device)
    lse_f = torch.empty((B, Hq, Lq), dtype=torch.float32, device=qv.device)
    q_chunk = max(16, min(Lq, max(16, 4_194_304 // max(Lk, 1))))
    for q0 in range(0, Lq, q_chunk):
        q1 = min(Lq, q0 + q_chunk)
        qc = qf[:, :, q0:q1, :]
        cq = q1 - q0
        if gqa == 1:
            sc = torch.matmul(qc, kf.transpose(-1, -2)) * scale
        else:
            sc = torch.matmul(qc.reshape(B, Hk, gqa * cq, D), kf.transpose(-1, -2)).reshape(B, Hq, cq, Lk) * scale
        lse_c = torch.logsumexp(sc, dim=-1)
        probs = torch.exp(sc - lse_c.unsqueeze(-1))
        if gqa == 1:
            oc = torch.matmul(probs, vf)
        else:
            oc = torch.matmul(probs.reshape(B, Hk, gqa * cq, Lk), vf).reshape(B, Hq, cq, D)
        out_f[:, :, q0:q1, :] = oc
        lse_f[:, :, q0:q1] = lse_c
    return out_f.transpose(1, 2).to(qv.dtype).contiguous(), lse_f.contiguous()


def apply_sinks_rescale(
    out_valid: Tensor,    # [1, valid, H_loc, D]
    base_e_lse: Tensor,   # [1, H_loc, valid] fp32 (natural log!)
    sinks: Tensor,        # [H_loc] fp32
    s_total: int,
) -> Tensor:
    """Apply `O_final = O * sigmoid(base_e_lse - sinks)` and zero-pad `[valid : s_total]` (`[s_total, H_loc, D]`)."""
    valid = out_valid.shape[1]
    h_loc = out_valid.shape[2]
    d_dim = out_valid.shape[3]
    if valid == 0:
        return torch.zeros((s_total, h_loc, d_dim), dtype=out_valid.dtype, device=out_valid.device)

    if out_valid.is_cuda:
        try:
            w2_mod = _find_w2_mod()
            if w2_mod is not None:
                ext = w2_mod._get_sm120_ext(out_valid.device)
                if (
                    ext is not None
                    and getattr(w2_mod, "_OK_SINK", False)
                    and d_dim == 128
                    and (h_loc % 8 == 0)
                    and out_valid.dtype == torch.bfloat16
                    and out_valid.is_contiguous()
                ):
                    s_c = sinks.float().contiguous()
                    # Pass exact lse_mult = 1.0 because `base_e_lse` is guaranteed natural log `ln`!
                    return ext.sink_rescale_sm120(out_valid, base_e_lse.contiguous(), s_c, s_total, valid, 1.0, w2_mod._use_pdl())
        except Exception:
            pass

    w = torch.sigmoid(base_e_lse[0].float().T - sinks.float().view(1, h_loc))  # [valid, h_loc]
    y = (out_valid[0].float() * w.unsqueeze(-1)).to(out_valid.dtype)
    if valid < s_total:
        y = torch.cat([y, y.new_zeros((s_total - valid, h_loc, d_dim))], dim=0)
    return y.contiguous()


class SM120SparseEngine:
    """Stateful GPU-resident SM120 Sparse Attention Engine for 1-GPU and 8-GPU MAGI-2."""

    def __init__(self, cfg: SparseConfig) -> None:
        self.cfg = cfg
        # 100% GPU-resident per-layer warm-start cluster states (NEVER offloaded over PCIe!)
        self._layer_states: dict[tuple[int, int], dict[str, Any]] = {}
        self._density_grids: dict[str, Tensor] = {}
        self._comm_streams: dict[int, torch.cuda.Stream] = {}
        self._mod_split_cache: dict[tuple[int, int, int], tuple[Tensor, Tensor, Tensor, int, int, bool]] = {}
        self._tls = threading.local()

        self._explicit_step: Optional[int] = None
        self._inferred_step: int = 0
        self._auto_fwd_count: int = 0
        self._last_step_seen: int = -1
        self.telemetry: list[dict[str, Any]] = []
        self.record_telemetry: bool = False
        self.last_call_stats: dict[str, Any] = {}

    def reset_state(self) -> None:
        """Clear cross-step warm-start cluster states between independent video generations."""
        self._layer_states.clear()
        self._mod_split_cache.clear()
        self._explicit_step = None
        self._inferred_step = 0
        self._auto_fwd_count = 0
        self._last_step_seen = -1
        self.telemetry.clear()
        self.last_call_stats = {}

    def set_step(self, step_idx: Optional[int]) -> None:
        self._explicit_step = None if step_idx is None else int(step_idx)

    def infer_step_from_audio_t(self, audio_t: float, *, audio_shift: float = 3.0, num_steps: Optional[int] = None) -> int:
        """Recover exact Euler diffusion step `i in [0, num_steps - 1]` from scalar `audio_t` with ZERO GPU sync!"""
        steps = int(num_steps or self.cfg.num_steps)
        s = max(0.0, min(1.0, float(audio_t)))
        if s >= 0.999999:
            step_i = 0
        else:
            denom = float(audio_shift) - s * (float(audio_shift) - 1.0)
            t_raw = s / max(denom, 1e-8)
            step_i = max(0, min(steps - 1, int(round((1.0 - t_raw) * steps))))
        if step_i <= self._last_step_seen and step_i == 0 and self._last_step_seen > 0:
            self._layer_states.clear()
        self._inferred_step = step_i
        self._last_step_seen = step_i
        return step_i

    @property
    def dma_overlap_floor(self) -> float:
        return compute_dma_overlap_floor(
            self.cfg.t_dma_ms,
            self.cfg.t_dense_attn_ms,
            t_overhead_ms=self.cfg.t_overhead_ms,
            t_non_attn_ms=self.cfg.t_non_attn_ms,
        )

    def _get_density_grid(self, cache_mode: str, world_size: int) -> Tensor:
        eff_dma_floor = self.dma_overlap_floor if world_size == 1 else 0.0
        key = f"{cache_mode}:ws{world_size}:{eff_dma_floor:.5f}"
        g = self._density_grids.get(key)
        if g is None:
            if not self.cfg.open_l2:
                eff_d = max(self.cfg.density, eff_dma_floor)
                g = torch.full((self.cfg.num_steps, self.cfg.num_layers), eff_d, dtype=torch.float64)
                d_layers = set(layer_set(self.cfg.dense_layers, limit=self.cfg.num_layers))
                if self.cfg.protect_boundary_layers and self.cfg.num_layers >= 1:
                    d_layers.update((0, self.cfg.num_layers - 1))
                g[: self.cfg.dense_steps, :] = 1.0
                for li in d_layers:
                    g[:, li] = 1.0
            else:
                g = build_open_l2_density_grid(
                    self.cfg.density,
                    num_steps=self.cfg.num_steps,
                    num_layers=self.cfg.num_layers,
                    dense_steps=self.cfg.dense_steps,
                    dense_layers=self.cfg.dense_layers,
                    protect_boundary_layers=self.cfg.protect_boundary_layers,
                    step_cache_mode=cache_mode,
                    layer_factors=self.cfg.layer_factors,
                    step_factors=self.cfg.step_factors,
                    d_min=self.cfg.d_sched_min,
                    d_max=self.cfg.d_sched_max,
                    dma_overlap_floor=eff_dma_floor,
                )
            self._density_grids[key] = g
        return g

    def target_density_for_call(self, step_idx: int, layer_idx: int, *, world_size: int = 1) -> float:
        cache_mode = normalize_step_cache_mode(self.cfg.step_cache_mode)
        grid = self._get_density_grid(cache_mode, world_size)
        s_cl = max(0, min(grid.shape[0] - 1, int(step_idx)))
        l_cl = max(0, min(grid.shape[1] - 1, int(layer_idx)))
        d = float(grid[s_cl, l_cl].item())
        if d <= 0.0:
            # Fallback if an unskipped step hits a 0 slot
            d = float(self.cfg.density)
        if world_size == 1 and self.dma_overlap_floor > 0.0 and d < 1.0:
            d = max(d, self.dma_overlap_floor)
        return d

    def get_comm_stream(self, device: torch.device) -> Optional[torch.cuda.Stream]:
        if not device.type == "cuda":
            return None
        idx = device.index if device.index is not None else torch.cuda.current_device()
        st = self._comm_streams.get(idx)
        if st is None:
            with torch.cuda.device(device):
                st = torch.cuda.Stream(device=device)
            self._comm_streams[idx] = st
        return st

    def _get_modality_split(
        self, mod_t: Tensor, dev: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, int, int, bool]:
        """Cache `(vid_i32, nv_i64, nv_i32, n_vid, n_nv, is_prefix_vid)` per modality slice (ZERO per-layer syncs!)."""
        key = (int(mod_t.data_ptr()), int(mod_t.numel()), int(mod_t.storage_offset()))
        cached = self._mod_split_cache.get(key)
        if cached is not None and cached[0].device == dev:
            return cached
        is_vid = mod_t.to(device=dev) == VIDEO_MOD
        vid_i32 = torch.nonzero(is_vid, as_tuple=False).squeeze(-1).to(torch.int32).contiguous()
        nv_i64 = torch.nonzero(~is_vid, as_tuple=False).squeeze(-1).to(torch.int64).contiguous()
        nv_i32 = nv_i64.to(torch.int32).contiguous()
        n_vid = int(vid_i32.numel())
        n_nv = int(nv_i64.numel())
        # Detect contiguous video prefix `[0 .. n_vid - 1]` so Q clustering uses zero-copy slice `qv[:, :n_vid]`!
        is_prefix_vid = False
        if n_vid > 0:
            if n_nv == 0:
                is_prefix_vid = True
            else:
                is_prefix_vid = bool((vid_i32[-1].item() == n_vid - 1) and (vid_i32[0].item() == 0))
        val = (vid_i32, nv_i64, nv_i32, n_vid, n_nv, is_prefix_vid)
        if len(self._mod_split_cache) >= 16:
            self._mod_split_cache.clear()
        self._mod_split_cache[key] = val
        return val

    def forward_raw_lse(
        self,
        qv: Tensor,                             # [B, Lq, Hq, D]
        kv: Tensor,                             # [B, Lk, Hk, D]
        vv: Tensor,                             # [B, Lk, Hk, D]
        *,
        step_idx: int = 0,
        layer_idx: int = 0,
        hop_id: int = 0,
        q_modality: Optional[Tensor] = None,    # [Lq] int64 (VIDEO=0, AUDIO=1, TEXT=2)
        k_modality: Optional[Tensor] = None,    # [Lk] int64 (VIDEO=0, AUDIO=1, TEXT=2)
        world_size: int = 1,
        force_density: Optional[float] = None,
    ) -> tuple[Tensor, Tensor]:
        """Core sparse/dense GQA attention returning `(out [B, Lq, Hq, D], base_e_lse [B, Hq, Lq] fp32)`."""
        B, Lq, Hq, D = qv.shape
        _, Lk, Hk, _ = kv.shape
        dev = qv.device
        scale = D ** -0.5
        bb = self.cfg.block_k
        gqa = Hq // Hk

        if Lq == 0 or Lk == 0:
            return (
                torch.zeros((B, Lq, Hq, D), dtype=qv.dtype, device=dev),
                torch.full((B, Hq, Lq), float("-inf"), dtype=torch.float32, device=dev),
            )

        d_call = float(force_density) if force_density is not None else self.target_density_for_call(
            step_idx, layer_idx, world_size=world_size
        )

        # Dense step/layer bypass or tiny sequences where sparse overhead > gain
        if d_call >= 0.999 or Lk <= 2 * bb or Lq <= bb:
            out_d, lse_d = run_dense_raw_attn_lse(qv, kv, vv)
            self._record_stats("dense", step_idx, layer_idx, 1.0, 1.0, step_jump=False)
            return out_d, lse_d

        # 1. Cached dynamic modality split (`VIDEO` vs `AUDIO + TEXT`) — ZERO per-layer GPU syncs!
        use_mod_q = self.cfg.dense_non_video and (q_modality is not None) and (q_modality.numel() == Lq)
        use_mod_k = self.cfg.dense_non_video and (k_modality is not None) and (k_modality.numel() == Lk)

        is_prefix_vid_q = False
        if use_mod_q and q_modality is not None:
            vid_q_idx, nv_q_idx, _nv_q_i32, n_vid_q, n_nv_q, is_prefix_vid_q = self._get_modality_split(q_modality, dev)
        else:
            vid_q_idx = None
            nv_q_idx = None
            n_vid_q = Lq
            n_nv_q = 0
            is_prefix_vid_q = True

        if n_vid_q <= bb:
            out_d, lse_d = run_dense_raw_attn_lse(qv, kv, vv)
            self._record_stats("dense", step_idx, layer_idx, 1.0, 1.0, step_jump=False)
            return out_d, lse_d

        if use_mod_k and k_modality is not None:
            vid_k_idx, _nv_k_i64, nv_k_idx, n_vid_k, n_nv_k, _is_prefix_vid_k = self._get_modality_split(k_modality, dev)
        else:
            vid_k_idx = None
            nv_k_idx = None
            n_vid_k = Lk
            n_nv_k = 0

        if n_vid_k <= bb:
            out_d, lse_d = run_dense_raw_attn_lse(qv, kv, vv)
            self._record_stats("dense", step_idx, layer_idx, 1.0, 1.0, step_jump=False)
            return out_d, lse_d

        nq = (n_vid_q + 127) // 128
        Lpad_q = nq * 128

        # 2. L1 Partition (`cov_aligned_kmeans` with warm-start + `w8s5` step-jump detection, or `fixed_bsa`)
        st_key = (int(layer_idx), int(hop_id))
        lst = self._layer_states.setdefault(st_key, {})
        prev_step = lst.get("last_step", -1)
        shape_sig = (B, Hq, Hk, D, n_vid_q, Lk, str(self.cfg.gqa_shared_routing))
        is_cold = (lst.get("shape_sig") != shape_sig) or (step_idx <= prev_step) or ("cent_k" not in lst)
        is_step_jump = (not is_cold) and ((step_idx - prev_step) > 1)
        call_cnt = 0 if is_cold else int(lst.get("count", 0))

        if is_cold:
            lst.clear()
            km_iters = self.cfg.km_cold_iters
            step_warm_sub_iters = 0
            do_upd = True
            refresh_cov = True
        elif is_step_jump:
            # S8 / w8s5 step-jump refresh: run 3 subsampled refinement iters + 1 full iter to prevent stale centroids!
            km_iters = 1
            step_warm_sub_iters = max(3, self.cfg.km_cold_iters // 3)
            do_upd = True
            refresh_cov = True
        else:
            do_upd = (call_cnt % max(1, self.cfg.km_update_every)) == 0
            km_iters = self.cfg.km_warm_iters
            step_warm_sub_iters = self.cfg.km_warm_sub_iters if do_upd else 0
            refresh_cov = do_upd or (not self.cfg.cache_cov_on_reuse)

        share_q_perm = self.cfg.gqa_shared_routing in (True, "group", "perm_only")
        share_q_route = self.cfg.gqa_shared_routing in (True, "group")
        nk = (Lk + bb - 1) // bb
        Lk_pad = nk * bb

        # Per-KV-group (`gc=1`, 8 Q-heads + 1 KV-head) streaming path for 1-GPU long sequences (5s/10s 720p):
        # Locks sparse transient VRAM to `< 2.0 GiB` even at `L=229K` while running identical global 64-head KKT!
        use_kv_group_stream = (
            _gpu_triton(qv)
            and B == 1
            and Hk >= 2
            and Hq > 8
            and (D & (D - 1)) == 0
            and (B * Hq * nq * nk > 16_000_000)
            and (not share_q_route)
            and (not share_q_perm)
            and self.cfg.kkt_global
            and self.cfg.subq_fp8
            and self.cfg.partition_mode == "cov_kmeans"
        )
        if use_kv_group_stream:
            offload_cent = bool(world_size == 1 and Lq >= 80_000 and qv.is_cuda)
            cov_stride_k = max(4, min(32, Lk // 2048))
            cov_stride_q = max(4, min(32, Lq // 2048))
            if refresh_cov or lst.get("M_q_kv") is None or lst.get("M_k_kv") is None:
                M_q_kv = compute_cov_metric(kv, stride=cov_stride_k)  # [Hk, D, D]
                q_for_mk = qv[:, ::cov_stride_q].reshape(1, -1, Hk, gqa, D).permute(0, 1, 3, 2, 4).reshape(1, -1, Hk, D)
                M_k_kv = compute_cov_metric(q_for_mk, mean_weight=0.25, mean_cap=16.0, stride=1)
                del q_for_mk
                if offload_cent:
                    lst["M_q_kv"] = M_q_kv.to("cpu", non_blocking=False)
                    lst["M_k_kv"] = M_k_kv.to("cpu", non_blocking=False)
                else:
                    lst["M_q_kv"] = M_q_kv
                    lst["M_k_kv"] = M_k_kv
            else:
                M_q_kv = lst["M_q_kv"].to(dev, non_blocking=True)
                M_k_kv = lst["M_k_kv"].to(dev, non_blocking=True)

            K_q_eff = max(2, min(self.cfg.k_q_clusters, max(2, n_vid_q // 32)))
            K_k_eff = max(2, min(self.cfg.k_k_clusters, max(2, n_vid_k // 32)))

            # K-side clustering & aligned KV permute (only Hk=8 heads!)
            prev_ck = None if is_cold else lst.get("cent_k")
            if prev_ck is not None and not prev_ck.is_cuda:
                prev_ck = prev_ck.to(dev, non_blocking=True)
            if vid_k_idx is not None and n_nv_k > 0:
                lay_k, cent_k = cov_aligned_kmeans(
                    kv, K=K_k_eff, iters=km_iters, centroids=prev_ck, M=M_k_kv,
                    block=bb, pin_first=0, pin_idx=nv_k_idx, tok_idx=vid_k_idx,
                    update_centroids=do_upd, tour=do_upd, warm_sub_iters=step_warm_sub_iters,
                )
                n_pin_k_blks = (n_nv_k + bb - 1) // bb
            else:
                lay_k, cent_k = cov_aligned_kmeans(
                    kv, K=K_k_eff, iters=km_iters, centroids=prev_ck, M=M_k_kv,
                    block=bb, pin_first=0, update_centroids=do_upd, tour=do_upd,
                    warm_sub_iters=step_warm_sub_iters,
                )
                n_pin_k_blks = 0
            perm_k = lay_k.perm
            del prev_ck, lay_k

            perm_k_pad = F.pad(perm_k, (0, Lk_pad - Lk), value=-1) if Lk_pad > Lk else perm_k
            kp = torch.empty((1, Lk_pad, Hk, D), dtype=kv.dtype, device=dev)
            vp = torch.empty((1, Lk_pad, Hk, D), dtype=vv.dtype, device=dev)
            pk_c = perm_k_pad.contiguous()
            nt_kv = triton.cdiv(Lk_pad, 32)
            _kv_aligned_perm_1d_kernel[(Hk * nt_kv,)](
                kv, vv, pk_c, kp, vp,
                Lk_pad, nt_kv, Hk,
                kv.stride(0), kv.stride(1), kv.stride(2),
                vv.stride(0), vv.stride(1), vv.stride(2),
                pk_c.stride(0), pk_c.stride(1),
                kp.stride(0), kp.stride(1), kp.stride(2),
                TILE=32, D=D, num_warps=4,
            )
            del perm_k, perm_k_pad, pk_c

            valid_blk_sz = torch.full((nk,), bb, dtype=torch.int32, device=dev)
            if Lk_pad > Lk and nk > 0:
                valid_blk_sz[-1] = Lk - (nk - 1) * bb

            k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_lognorm, head_log_vnorm = fused_k_block_stats_fp8_dispatch(
                kp, vp, valid_blk_sz, block_k=bb, use_w6=self.cfg.use_w6_kernels
            )
            # Clone small K stats so w6 workspace reuse in Q loops cannot alias them
            k_mean = k_mean.clone()
            v_mean = v_mean.clone()
            k_var = k_var.clone()
            k_blk_fp8 = k_blk_fp8.clone()
            k_blk_scale = k_blk_scale.clone()
            v_res_lognorm = v_res_lognorm.clone()
            head_log_vnorm = head_log_vnorm.clone()

            # Pass A: Stream 1 KV-group (gqa=8 Q-heads) at a time -> Q k-means + prototypes + coarse 256-bin histogram!
            valid_q_1d = (torch.arange(Lpad_q, device=dev) < n_vid_q).contiguous()
            hist_hi = torch.zeros((Hq, 256), dtype=torch.int32, device=dev)
            N_tot = nq * nk
            TILE_H = 4096
            nt_row = triton.cdiv(N_tot, TILE_H)
            kf = max(0, min(int(n_pin_k_blks), nk))
            lo_k = max(1, kf) if nk > 0 else 0
            d_cap_eff = max(float(self.cfg.d_cap_max), min(1.0, d_call + 0.10))
            hi_k = min(nk, max(lo_k, int(math.ceil(d_cap_eff * nk))))
            k_target_row = max(lo_k, min(hi_k, int(round(d_call * nk))))
            k_target_head = nq * k_target_row
            d_min_eff = float(self.cfg.d_head_min) if d_call >= float(self.cfg.d_head_min) else (d_call * 0.75)
            k_min_row_avg = max(lo_k, min(k_target_row, int(math.ceil(d_min_eff * nk))))
            k_min_head = max(nq * lo_k, min(k_target_head, int(math.ceil(d_min_eff * nq * nk))))
            k_min_head = max(k_min_head, nq * k_min_row_avg) if k_target_head >= nq * k_min_row_avg else k_min_head
            k_max_head = min(nq * hi_k, max(k_target_head, int(math.floor(d_cap_eff * nq * nk))))
            need_tail = self.cfg.tail_mode != "none"

            prev_cq_all = None if is_cold else lst.get("cent_q")
            new_cq_list: list[Tensor] = []
            saved_grp: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = []

            for g in range(Hk):
                qh0, qh1 = g * gqa, (g + 1) * gqa
                prev_cq_g = None
                if prev_cq_all is not None:
                    prev_cq_g = prev_cq_all[qh0:qh1].to(dev, non_blocking=True) if not prev_cq_all.is_cuda else prev_cq_all[qh0:qh1]
                M_q_g = M_q_kv[g : g + 1].expand(gqa, D, D).contiguous()
                q_km_g = qv[:, :n_vid_q, qh0:qh1] if is_prefix_vid_q else qv[:, :, qh0:qh1]
                lay_q_g, cent_q_g = cov_aligned_kmeans(
                    q_km_g, K=K_q_eff, iters=km_iters, centroids=prev_cq_g, M=M_q_g,
                    block=128, pin_first=0, tok_idx=(None if is_prefix_vid_q else vid_q_idx),
                    update_centroids=do_upd, tour=do_upd, warm_sub_iters=step_warm_sub_iters,
                )
                perm_q_pad_g = F.pad(lay_q_g.perm, (0, Lpad_q - n_vid_q), value=-1) if Lpad_q > n_vid_q else lay_q_g.perm
                del lay_q_g, prev_cq_g, M_q_g
                new_cq_list.append(cent_q_g.to("cpu", non_blocking=False) if offload_cent else cent_q_g)
                del cent_q_g

                qp_g, qm_g, qex2_g, _, _, q_pair_fp8_g, q_pair_scale_g, q_proto_ex2_g = fused_q_prototypes_fp8_dispatch(
                    qv[:, :, qh0:qh1], perm_q_pad_g, valid_q_1d, scale,
                    subq_mode=self.cfg.subq_mode, pc_iters=self.cfg.pc_iters,
                    need_bf16_halves=False, use_w6=self.cfg.use_w6_kernels,
                )
                del qp_g  # Freed immediately (saves 3.5 GiB on 10s 720p!)

                logp_g, lse0_g, _ = score_subq_2proto_fp8_dispatch(
                    q_pair_fp8_g, q_pair_scale_g,
                    k_blk_fp8[:, g : g + 1], k_blk_scale[:, g : g + 1],
                    valid_blk_sz,
                    v_res_bias=v_res_lognorm[:, g : g + 1],
                    beta_kbias=self.cfg.beta_kbias,
                    share_gqa_router=False,
                    kkt_global=True,
                    use_w6=self.cfg.use_w6_kernels,
                )
                _fp32_hist_hi_unpinned_1d_kernel[(gqa * nt_row,)](
                    logp_g.contiguous(), valid_blk_sz, hist_hi[qh0:qh1], nq, nk, kf, nt_row, TILE=TILE_H, num_warps=4
                )
                saved_grp.append((
                    perm_q_pad_g.contiguous(),
                    qm_g.clone(),
                    qex2_g.clone(),
                    q_pair_fp8_g.clone(),
                    q_pair_scale_g.clone(),
                    q_proto_ex2_g.clone(),
                    lse0_g.clone(),
                ))
                del logp_g, qm_g, qex2_g, q_pair_fp8_g, q_pair_scale_g, q_proto_ex2_g, lse0_g

            # Save centroids across steps in reusable PAGEABLE CPU RAM (zero CachingHostAllocator leak!)
            cent_q_cat = torch.cat(new_cq_list, dim=0)
            if offload_cent:
                cq_prev = lst.get("cent_q")
                if cq_prev is not None and (not cq_prev.is_cuda) and cq_prev.shape == cent_q_cat.shape and cq_prev.dtype == cent_q_cat.dtype:
                    cq_prev.copy_(cent_q_cat)
                else:
                    lst["cent_q"] = cent_q_cat.contiguous()
                ck_prev = lst.get("cent_k")
                if ck_prev is not None and (not ck_prev.is_cuda) and ck_prev.shape == cent_k.shape and ck_prev.dtype == cent_k.dtype:
                    ck_prev.copy_(cent_k.detach().to("cpu", non_blocking=False))
                else:
                    lst["cent_k"] = cent_k.detach().to("cpu", non_blocking=False).contiguous()
            else:
                lst["cent_q"] = cent_q_cat
                lst["cent_k"] = cent_k
            del new_cq_list, cent_q_cat, cent_k
            lst["shape_sig"] = shape_sig
            lst["last_step"] = step_idx
            lst["count"] = call_cnt + 1

            # Global 64-head Floored Cross-Head KKT budget allocation (bit-identical to non-streamed!)
            extra_tgt = max(0, k_target_head - nq * kf)
            extra_min = max(0, min(extra_tgt, k_min_head - nq * kf))
            extra_max = min(nq * max(0, hi_k - kf), max(extra_tgt, k_max_head - nq * kf))
            if self.cfg.kkt_cross_head and Hq > 1 and extra_min < extra_max:
                if self.cfg.kkt_cross_vnorm and head_log_vnorm is not None:
                    hvn = head_log_vnorm.float().unsqueeze(2).expand(1, Hk, gqa).reshape(Hq)
                    h_shift_f = (hvn - hvn.mean()).contiguous()
                    use_sh = True
                else:
                    h_shift_f = torch.zeros((Hq,), dtype=torch.float32, device=dev)
                    use_sh = False
                rank_k = torch.empty((Hq,), dtype=torch.int32, device=dev)
                _kkt_cross_head_alloc_1d_kernel[(1,)](
                    hist_hi, h_shift_f, rank_k,
                    Hq, N_tot, Hq * extra_tgt, max(1, extra_min) if extra_max > 0 else 0, max(1, extra_max),
                    USE_HSHIFT=use_sh, num_warps=4,
                )
                kh = rank_k.view(1, Hq).to(torch.int64).clamp(extra_min, extra_max)
                total_target = Hq * extra_tgt
                for _ in range(2):
                    rem_w = total_target - kh.sum(dim=-1)
                    can_add = (kh < extra_max).to(torch.int64)
                    can_sub = (kh > extra_min).to(torch.int64)
                    inc = ((rem_w.unsqueeze(-1) > 0) & (can_add > 0) & (can_add.cumsum(dim=-1) <= rem_w.unsqueeze(-1))).to(torch.int64)
                    dec = ((rem_w.unsqueeze(-1) < 0) & (can_sub > 0) & (can_sub.cumsum(dim=-1) <= (-rem_w).unsqueeze(-1))).to(torch.int64)
                    kh = (kh + inc - dec).clamp(extra_min, extra_max)
                    rem2 = total_target - kh.sum(dim=-1)
                    elig_up = (kh < extra_max) & (rem2.unsqueeze(-1) > 0)
                    elig_dn = (kh > extra_min) & (rem2.unsqueeze(-1) < 0)
                    step_up = torch.where(elig_up, torch.minimum(extra_max - kh, rem2.unsqueeze(-1).clamp_min(0) // elig_up.sum(dim=-1, keepdim=True).clamp_min(1)), torch.zeros_like(kh))
                    step_dn = torch.where(elig_dn, torch.minimum(kh - extra_min, (-rem2).unsqueeze(-1).clamp_min(0) // elig_dn.sum(dim=-1, keepdim=True).clamp_min(1)), torch.zeros_like(kh))
                    kh = (kh + step_up - step_dn).clamp(extra_min, extra_max)
                k_head_i32 = kh.reshape(Hq).to(torch.int32).contiguous()
            else:
                k_head_i32 = torch.full((Hq,), extra_tgt, dtype=torch.int32, device=dev)

            target_hi = torch.empty((Hq,), dtype=torch.int32, device=dev)
            rem_in_bin = torch.empty((Hq,), dtype=torch.int32, device=dev)
            _kkt_coarse_bin_per_head_1d_kernel[(Hq,)](hist_hi, k_head_i32, target_hi, rem_in_bin, num_warps=4)
            del hist_hi, k_head_i32

            # Pass B: Stream 1 KV-group (8 Q-heads + 1 KV-head) -> fine tau + select/pack + BivTN + gather-KV!
            out_full = torch.zeros((1, Lq, Hq, D), dtype=qv.dtype, device=dev)
            lse_full = torch.full((1, Hq, Lq), float("-inf"), dtype=torch.float32, device=dev)
            max_sel_k = max(1, min(nk, hi_k))
            avg_log_bsz = float(math.log(max(1.0, float(Lk) / max(1, nk))))
            log_alpha = math.log(float(self.cfg.tail_alpha))
            tot_k_tok = valid_blk_sz.float().sum().clamp_min(1.0)
            hd_all = torch.empty((1, Hq), dtype=torch.float32, device=dev)
            nt_q_perm = triton.cdiv(Lpad_q, 32)

            for g in range(Hk):
                qh0, qh1 = g * gqa, (g + 1) * gqa
                perm_q_pad_g, qm_g, qex2_g, q_pair_fp8_g, q_pair_scale_g, q_proto_ex2_g, lse0_g = saved_grp[g]
                saved_grp[g] = None  # type: ignore[assignment]

                logp_g, _, _ = score_subq_2proto_fp8_dispatch(
                    q_pair_fp8_g, q_pair_scale_g,
                    k_blk_fp8[:, g : g + 1], k_blk_scale[:, g : g + 1],
                    valid_blk_sz,
                    v_res_bias=v_res_lognorm[:, g : g + 1],
                    beta_kbias=self.cfg.beta_kbias,
                    share_gqa_router=False,
                    kkt_global=True,
                    use_w6=self.cfg.use_w6_kernels,
                )
                logp_gc = logp_g.contiguous()
                del logp_g, q_pair_fp8_g, q_pair_scale_g

                hist_lo_g = torch.zeros((gqa, 256), dtype=torch.int32, device=dev)
                _fp32_hist_lo_unpinned_1d_kernel[(gqa * nt_row,)](
                    logp_gc, valid_blk_sz, target_hi[qh0:qh1], hist_lo_g, nq, nk, kf, nt_row, TILE=TILE_H, num_warps=4
                )
                tau_u16_g = torch.empty((gqa,), dtype=torch.int32, device=dev)
                tau_f32_g = torch.empty((gqa,), dtype=torch.float32, device=dev)
                _kkt_fine_tau_per_head_1d_kernel[(gqa,)](
                    hist_lo_g, target_hi[qh0:qh1], rem_in_bin[qh0:qh1], tau_u16_g, tau_f32_g, num_warps=4
                )
                del hist_lo_g

                sel_idx_g = torch.empty((1, gqa, nq, max_sel_k), dtype=torch.int32, device=dev)
                counts_g = torch.empty((1, gqa, nq), dtype=torch.int32, device=dev)
                row_toks_g = torch.empty((1, gqa, nq), dtype=torch.float32, device=dev)
                tail_bias_g = torch.empty((1, gqa, nq, nk), dtype=torch.float32, device=dev) if need_tail else None
                tb_arg_g = tail_bias_g if tail_bias_g is not None else row_toks_g
                _kkt_select_pack_tail_1d_kernel[(gqa * nq,)](
                    logp_gc, valid_blk_sz, tau_u16_g,
                    sel_idx_g, counts_g, tb_arg_g, row_toks_g,
                    nq, nk, kf, max_sel_k, log_alpha,
                    EMIT_TAIL=need_tail, TILE=128, num_warps=4,
                )
                del logp_gc, tau_u16_g
                hd_all[:, qh0:qh1] = row_toks_g.sum(dim=-1) / (nq * tot_k_tok)
                del row_toks_g

                if need_tail and tail_bias_g is not None and self.cfg.tail_mode in ("trunc_normal", "jensen"):
                    th_raw_g = tau_f32_g.view(1, gqa, 1) + torch.where(torch.isfinite(lse0_g), lse0_g, torch.zeros_like(lse0_g))
                    th_logit_g = th_raw_g - avg_log_bsz
                    correct_tail_bias_(
                        tail_bias_g, qex2_g, k_var[:, g : g + 1], valid_blk_sz, scale,
                        mode=self.cfg.tail_mode, alpha=self.cfg.tail_alpha, tn_c_sig=self.cfg.tn_c_sig,
                        qm=qm_g, k_blk=k_mean[:, g : g + 1], th_raw=th_logit_g,
                        q_proto_ex2=(q_proto_ex2_g if self.cfg.tn_bivar else None), tn_rho=self.cfg.tn_rho,
                    )
                    del th_raw_g, th_logit_g
                del qm_g, qex2_g, q_proto_ex2_g, lse0_g, tau_f32_g

                qp_g = torch.empty((1, Lpad_q, gqa, D), dtype=qv.dtype, device=dev)
                q_sl = qv[:, :, qh0:qh1]
                _q_aligned_perm_only_1d_kernel[(gqa * nt_q_perm,)](
                    q_sl, perm_q_pad_g, qp_g,
                    Lpad_q, nt_q_perm, gqa,
                    q_sl.stride(0), q_sl.stride(1), q_sl.stride(2),
                    perm_q_pad_g.stride(0), perm_q_pad_g.stride(1),
                    qp_g.stride(0), qp_g.stride(1), qp_g.stride(2),
                    TILE=32, D=D, num_warps=4,
                )
                out_g, lse_g = gather_kv_extra_sm120_dispatch(
                    qp_g,
                    kp[:, :, g : g + 1],
                    vp[:, :, g : g + 1],
                    sel_idx_g,
                    counts_g,
                    k_mean[:, g : g + 1] if need_tail else None,
                    v_mean[:, g : g + 1] if need_tail else None,
                    tail_bias_g if need_tail else None,
                    scale,
                    valid_blk_sz=valid_blk_sz,
                    block_k=bb,
                    main_precision=self.cfg.main_precision,
                    head_lpt=self.cfg.head_lpt,
                    perm_q_pad=perm_q_pad_g,
                    valid_q_len=n_vid_q,
                    out_len=Lq,
                    sinks=None,
                    use_w6=self.cfg.use_w6_kernels,
                )
                out_full[:, :, qh0:qh1, :].copy_(out_g)
                lse_full[:, qh0:qh1, :].copy_(lse_g)
                del qp_g, sel_idx_g, counts_g, tail_bias_g, perm_q_pad_g, out_g, lse_g

            del saved_grp, kp, vp, k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_lognorm, head_log_vnorm, M_q_kv, M_k_kv, valid_blk_sz, valid_q_1d, target_hi, rem_in_bin

            # Release `_w6_kernels` scratch slabs before MoE runs so 0.0 GiB sparse workspace co-resides with MoE!
            if Lq >= 80_000:
                ws_pool = _get_w6_workspace(dev)
                if ws_pool is not None:
                    ws_pool.clear()

            # Exact Dense AUDIO + TEXT Query Protection sequentially on MAIN stream!
            if n_nv_q > 0 and nv_q_idx is not None:
                q_nv = qv.index_select(1, nv_q_idx).contiguous()
                out_nv, lse_nv = run_dense_raw_attn_lse(q_nv, kv, vv)
                out_full[:, nv_q_idx, :, :] = out_nv
                lse_full[:, :, nv_q_idx] = lse_nv

            act_d = float(hd_all.mean().item()) if self.record_telemetry else d_call
            min_hd = float(hd_all.min().item()) if self.record_telemetry else min(d_call, self.cfg.d_head_min)
            self._record_stats("sparse", step_idx, layer_idx, act_d, min_hd, step_jump=is_step_jump, head_densities=hd_all)
            return out_full, lse_full

        if self.cfg.partition_mode == "fixed_bsa":
            if vid_q_idx is not None:
                perm_q = vid_q_idx.view(1, 1, n_vid_q).expand(B, Hq, n_vid_q).contiguous()
            else:
                perm_q = torch.arange(n_vid_q, device=dev, dtype=torch.int32).view(1, 1, n_vid_q).expand(B, Hq, n_vid_q).contiguous()
            if vid_k_idx is not None and nv_k_idx is not None and n_nv_k > 0:
                cat_k = torch.cat([nv_k_idx, vid_k_idx], dim=0)
                perm_k = cat_k.view(1, 1, Lk).expand(B, Hk, Lk).contiguous()
            else:
                perm_k = torch.arange(Lk, device=dev, dtype=torch.int32).view(1, 1, Lk).expand(B, Hk, Lk).contiguous()
            n_pin_k_blks = (n_nv_k + bb - 1) // bb if n_nv_k > 0 else 0
        else:
            cov_stride_k = max(4, min(32, Lk // 2048))
            cov_stride_q = max(4, min(32, Lq // 2048))
            if refresh_cov or lst.get("M_q_kv") is None or lst.get("M_k_kv") is None:
                M_q_kv = compute_cov_metric(kv, stride=cov_stride_k)  # [B*Hk, D, D]
                # Pool the `gqa` Q-heads sharing each KV-head for K's exact query-sensitivity metric `M_k_kv [B*Hk, D, D]`
                q_for_mk = qv[:, ::cov_stride_q].reshape(B, -1, Hk, gqa, D).permute(0, 1, 3, 2, 4).reshape(B, -1, Hk, D)
                M_k_kv = compute_cov_metric(q_for_mk, mean_weight=0.25, mean_cap=16.0, stride=1)
                lst["M_q_kv"] = M_q_kv
                lst["M_k_kv"] = M_k_kv
            else:
                M_q_kv = lst["M_q_kv"]
                M_k_kv = lst["M_k_kv"]

            K_q_eff = max(2, min(self.cfg.k_q_clusters, max(2, n_vid_q // 32)))
            K_k_eff = max(2, min(self.cfg.k_k_clusters, max(2, n_vid_k // 32)))

            if share_q_perm and gqa > 1:
                # 8:1 GQA Group-Shared Q Clustering: cluster once per KV group `Hk` (8x less k-means overhead!)
                q_src_g = qv[:, :n_vid_q] if is_prefix_vid_q else qv
                q_grp = q_src_g.reshape(B, q_src_g.shape[1], Hk, gqa, D).float().mean(dim=3).to(qv.dtype).contiguous()
                lay_q_g, cent_q = cov_aligned_kmeans(
                    q_grp,
                    K=K_q_eff,
                    iters=km_iters,
                    centroids=(None if is_cold else lst.get("cent_q")),
                    M=M_q_kv,
                    block=128,
                    pin_first=0,
                    tok_idx=(None if is_prefix_vid_q else vid_q_idx),
                    update_centroids=do_upd,
                    tour=do_upd,
                    warm_sub_iters=(self.cfg.km_warm_sub_iters if (not is_cold and do_upd) else 0),
                )
                perm_q = lay_q_g.perm.unsqueeze(2).expand(B, Hk, gqa, n_vid_q).reshape(B, Hq, n_vid_q).contiguous()
            else:
                M_q_hq = M_q_kv.view(B, Hk, 1, D, D).expand(B, Hk, gqa, D, D).reshape(B * Hq, D, D).contiguous()
                q_km_in = qv[:, :n_vid_q] if is_prefix_vid_q else qv
                lay_q, cent_q = cov_aligned_kmeans(
                    q_km_in,
                    K=K_q_eff,
                    iters=km_iters,
                    centroids=(None if is_cold else lst.get("cent_q")),
                    M=M_q_hq,
                    block=128,
                    pin_first=0,
                    tok_idx=(None if is_prefix_vid_q else vid_q_idx),
                    update_centroids=do_upd,
                    tour=do_upd,
                    warm_sub_iters=(self.cfg.km_warm_sub_iters if (not is_cold and do_upd) else 0),
                )
                perm_q = lay_q.perm

            # K-side clustering runs natively on `Hk` KV-heads (8x less overhead!) with non-video K tokens pinned first!
            if vid_k_idx is not None and n_nv_k > 0:
                lay_k, cent_k = cov_aligned_kmeans(
                    kv,
                    K=K_k_eff,
                    iters=km_iters,
                    centroids=(None if is_cold else lst.get("cent_k")),
                    M=M_k_kv,
                    block=bb,
                    pin_first=0,
                    pin_idx=nv_k_idx,
                    tok_idx=vid_k_idx,
                    update_centroids=do_upd,
                    tour=do_upd,
                    warm_sub_iters=(self.cfg.km_warm_sub_iters if (not is_cold and do_upd) else 0),
                )
                n_pin_k_blks = (n_nv_k + bb - 1) // bb
            else:
                lay_k, cent_k = cov_aligned_kmeans(
                    kv,
                    K=K_k_eff,
                    iters=km_iters,
                    centroids=(None if is_cold else lst.get("cent_k")),
                    M=M_k_kv,
                    block=bb,
                    pin_first=0,
                    update_centroids=do_upd,
                    tour=do_upd,
                    warm_sub_iters=(self.cfg.km_warm_sub_iters if (not is_cold and do_upd) else 0),
                )
                n_pin_k_blks = 0
            perm_k = lay_k.perm

            lst["cent_q"] = cent_q
            lst["cent_k"] = cent_k
            lst["shape_sig"] = shape_sig
            lst["last_step"] = step_idx
            lst["count"] = call_cnt + 1

        # 3. Permute K/V into block-aligned `[B, Lk_pad, Hk, D]` (1-launch fused Triton kernel, zero extra KV copies!)
        nk = (Lk + bb - 1) // bb
        Lk_pad = nk * bb
        perm_k_pad = F.pad(perm_k, (0, Lk_pad - Lk), value=-1) if Lk_pad > Lk else perm_k
        if _gpu_triton(kv) and kv.stride(-1) == 1 and vv.stride(-1) == 1 and (D & (D - 1)) == 0 and Lk_pad > 0:
            kp = torch.empty((B, Lk_pad, Hk, D), dtype=kv.dtype, device=dev)
            vp = torch.empty((B, Lk_pad, Hk, D), dtype=vv.dtype, device=dev)
            pk_c = perm_k_pad.contiguous()
            nt_kv = triton.cdiv(Lk_pad, 32)
            _kv_aligned_perm_1d_kernel[(B * Hk * nt_kv,)](
                kv, vv, pk_c, kp, vp,
                Lk_pad, nt_kv, Hk,
                kv.stride(0), kv.stride(1), kv.stride(2),
                vv.stride(0), vv.stride(1), vv.stride(2),
                pk_c.stride(0), pk_c.stride(1),
                kp.stride(0), kp.stride(1), kp.stride(2),
                TILE=32, D=D, num_warps=4,
            )
        else:
            valid_k_pad = perm_k_pad >= 0
            pk_safe = perm_k_pad.clamp(min=0).long().unsqueeze(-1).expand(B, Hk, Lk_pad, D)
            kp_hm = torch.gather(kv.transpose(1, 2), 2, pk_safe)
            vp_hm = torch.gather(vv.transpose(1, 2), 2, pk_safe)
            if Lk_pad > Lk:
                kp_hm = torch.where(valid_k_pad.unsqueeze(-1), kp_hm, torch.zeros_like(kp_hm))
                vp_hm = torch.where(valid_k_pad.unsqueeze(-1), vp_hm, torch.zeros_like(vp_hm))
            kp = kp_hm.transpose(1, 2).contiguous()  # [B, Lk_pad, Hk, D]
            vp = vp_hm.transpose(1, 2).contiguous()  # [B, Lk_pad, Hk, D]
            del kp_hm, vp_hm

        valid_blk_sz = torch.full((nk,), bb, dtype=torch.int32, device=dev)
        if Lk_pad > Lk and nk > 0:
            valid_blk_sz[-1] = Lk - (nk - 1) * bb

        k_mean, v_mean, k_var, k_blk_fp8, k_blk_scale, v_res_lognorm, head_log_vnorm = fused_k_block_stats_fp8_dispatch(
            kp, vp, valid_blk_sz, block_k=bb, use_w6=self.cfg.use_w6_kernels
        )

        # 4. Q 2-Prototype FP8 Sub-Q + Zero-Sync Floored Cross-Head KKT + Bivariate TN Tail Compensation
        perm_q_pad = F.pad(perm_q, (0, Lpad_q - n_vid_q), value=-1) if Lpad_q > n_vid_q else perm_q
        valid_q_1d = (torch.arange(Lpad_q, device=dev) < n_vid_q).contiguous()

        qp, qm, qex2, q_lo, q_hi, q_pair_fp8, q_pair_scale, q_proto_ex2 = fused_q_prototypes_fp8_dispatch(
            qv,
            perm_q_pad,
            valid_q_1d,
            scale,
            subq_mode=self.cfg.subq_mode,
            pc_iters=self.cfg.pc_iters,
            need_bf16_halves=(not self.cfg.subq_fp8),
            use_w6=self.cfg.use_w6_kernels,
        )

        if self.cfg.subq_fp8:
            logp_scores, lse0, _ = score_subq_2proto_fp8_dispatch(
                q_pair_fp8,
                q_pair_scale,
                k_blk_fp8,
                k_blk_scale,
                valid_blk_sz,
                v_res_bias=v_res_lognorm,
                beta_kbias=self.cfg.beta_kbias,
                share_gqa_router=(share_q_route and gqa > 1),
                kkt_global=self.cfg.kkt_global,
                use_w6=self.cfg.use_w6_kernels,
            )
        else:
            q_cat_bf16 = torch.stack([q_lo.float() * scale, q_hi.float() * scale], dim=3).reshape(B, Hq, 2 * nq, D)
            raw2_bf = _gqa_mm(q_cat_bf16, k_mean, torch.float32).view(B, Hq, nq, 2, nk)
            empty_b = valid_blk_sz <= 0
            lsz = torch.where(empty_b, torch.full_like(valid_blk_sz, float("-inf"), dtype=torch.float32), valid_blk_sz.float().clamp_min(1.0).log())
            s0 = raw2_bf[:, :, :, 0, :] + lsz.view(1, 1, 1, nk)
            s1 = raw2_bf[:, :, :, 1, :] + lsz.view(1, 1, 1, nk)
            lse0 = torch.logsumexp(s0, dim=-1)
            lse1 = torch.logsumexp(s1, dim=-1)
            a = (s0 - lse0.unsqueeze(-1)) if self.cfg.kkt_global else s0
            b_s = (s1 - lse1.unsqueeze(-1)) if self.cfg.kkt_global else (s1 + (lse0 - lse1).unsqueeze(-1))
            t = (1.0 - 0.34 * (a - b_s).abs()).clamp_min(0.0)
            logp_scores = torch.maximum(a, b_s) + _LN2 * (t * t)
            if self.cfg.beta_kbias > 0.0:
                vb = v_res_lognorm.unsqueeze(2).expand(B, Hk, gqa, nk).reshape(B, Hq, nk) if gqa > 1 else v_res_lognorm
                logp_scores = logp_scores + self.cfg.beta_kbias * vb.unsqueeze(2)
            logp_scores.masked_fill_(empty_b.view(1, 1, 1, nk), float("-inf"))

        need_tail = self.cfg.tail_mode != "none"
        if share_q_route and gqa > 1:
            # Pool log-probabilities across the `gqa` Q-heads sharing each KV-head -> 8x smaller KKT & shared indices!
            if logp_scores.shape[1] == Hk:
                sc_grp = logp_scores
                lse0_grp = lse0
                lse0_hq = lse0.unsqueeze(2).expand(B, Hk, gqa, nq)
            else:
                sc_grp = torch.logsumexp(logp_scores.view(B, Hk, gqa, nq, nk), dim=2) - math.log(float(gqa))
                lse0_grp = lse0.view(B, Hk, gqa, nq).mean(dim=2)
                lse0_hq = lse0.view(B, Hk, gqa, nq)
            sel_grp, tb_grp = floored_cross_head_kkt_select(
                sc_grp,
                lse0_grp,
                valid_blk_sz,
                d_call,
                n_pin_k_blks=n_pin_k_blks,
                kkt_global=self.cfg.kkt_global,
                kkt_cross_head=self.cfg.kkt_cross_head,
                kkt_cross_vnorm=self.cfg.kkt_cross_vnorm,
                head_log_vnorm=head_log_vnorm,
                d_head_min=self.cfg.d_head_min,
                d_cap_max=self.cfg.d_cap_max,
                tail_alpha=self.cfg.tail_alpha,
                emit_tail_bias=need_tail,
            )
            max_sk = sel_grp.idx.shape[-1]
            sel = BlockSelection(
                idx=sel_grp.idx.unsqueeze(2).expand(B, Hk, gqa, nq, max_sk).reshape(B, Hq, nq, max_sk).contiguous(),
                count=sel_grp.count.unsqueeze(2).expand(B, Hk, gqa, nq).reshape(B, Hq, nq).contiguous(),
                attended_mask=(
                    sel_grp.attended_mask.unsqueeze(2).expand(B, Hk, gqa, nq, nk).reshape(B, Hq, nq, nk)
                    if sel_grp.attended_mask is not None
                    else None
                ),
                head_densities=(
                    sel_grp.head_densities.unsqueeze(2).expand(B, Hk, gqa).reshape(B, Hq).contiguous()
                    if sel_grp.head_densities is not None
                    else None
                ),
                tau_h=(
                    sel_grp.tau_h.unsqueeze(2).expand(B, Hk, gqa).reshape(B, Hq).contiguous()
                    if sel_grp.tau_h is not None
                    else None
                ),
                th_raw=(
                    (sel_grp.tau_h.unsqueeze(2).unsqueeze(-1) + lse0_hq).reshape(B, Hq, nq).contiguous()
                    if sel_grp.tau_h is not None
                    else None
                ),
            )
            tail_bias = (
                tb_grp.unsqueeze(2).expand(B, Hk, gqa, nq, nk).reshape(B, Hq, nq, nk).clone().contiguous()
                if tb_grp is not None
                else None
            )
        else:
            sel, tail_bias = floored_cross_head_kkt_select(
                logp_scores,
                lse0,
                valid_blk_sz,
                d_call,
                n_pin_k_blks=n_pin_k_blks,
                kkt_global=self.cfg.kkt_global,
                kkt_cross_head=self.cfg.kkt_cross_head,
                kkt_cross_vnorm=self.cfg.kkt_cross_vnorm,
                head_log_vnorm=head_log_vnorm,
                d_head_min=self.cfg.d_head_min,
                d_cap_max=self.cfg.d_cap_max,
                tail_alpha=self.cfg.tail_alpha,
                emit_tail_bias=need_tail,
            )

        if need_tail and tail_bias is not None and self.cfg.tail_mode in ("trunc_normal", "jensen"):
            # Adjust `th_raw` from block-mass score `scale * q·k + ln(bsz)` to mean-key logit `scale * q·k`
            avg_log_bsz = float(math.log(max(1.0, float(Lk) / max(1, nk))))
            th_logit = (sel.th_raw - avg_log_bsz) if sel.th_raw is not None else None
            correct_tail_bias_(
                tail_bias,
                qex2,
                k_var,
                valid_blk_sz,
                scale,
                mode=self.cfg.tail_mode,
                alpha=self.cfg.tail_alpha,
                tn_c_sig=self.cfg.tn_c_sig,
                qm=qm if th_logit is not None else None,
                k_blk=k_mean if th_logit is not None else None,
                th_raw=th_logit,
                q_proto_ex2=(q_proto_ex2 if self.cfg.tn_bivar else None),
                tn_rho=self.cfg.tn_rho,
            )

        # 5. Execute SM120 Native-GQA Sparse Gather-KV + Centroid Tail -> `(out, base_e_lse)`
        out_full, lse_full = gather_kv_extra_sm120_dispatch(
            qp,
            kp,
            vp,
            sel.idx,
            sel.count,
            k_mean if need_tail else None,
            v_mean if need_tail else None,
            tail_bias if need_tail else None,
            scale,
            valid_blk_sz=valid_blk_sz,
            block_k=bb,
            main_precision=self.cfg.main_precision,
            head_lpt=self.cfg.head_lpt,
            perm_q_pad=perm_q_pad,
            valid_q_len=n_vid_q,
            out_len=Lq,
            sinks=None,
            use_w6=self.cfg.use_w6_kernels,
        )

        # 6. Exact Dense `AUDIO + TEXT` Query Protection (`dense_non_video=True`) sequentially on MAIN stream!
        # NEVER spawns a secondary CUDA stream (avoiding SM contention per H200 negative prior!).
        if n_nv_q > 0 and nv_q_idx is not None:
            q_nv = qv.index_select(1, nv_q_idx).contiguous()
            out_nv, lse_nv = run_dense_raw_attn_lse(q_nv, kv, vv)
            out_full[:, nv_q_idx, :, :] = out_nv
            lse_full[:, :, nv_q_idx] = lse_nv

        hd = sel.head_densities
        act_d = float(hd.mean().item()) if (hd is not None and not hd.is_cuda) else d_call
        min_hd = float(hd.min().item()) if (hd is not None and not hd.is_cuda) else min(d_call, self.cfg.d_head_min)
        if hd is not None and hd.is_cuda and self.record_telemetry:
            act_d = float(hd.mean().item())
            min_hd = float(hd.min().item())
        self._record_stats("sparse", step_idx, layer_idx, act_d, min_hd, step_jump=is_step_jump, head_densities=hd)
        return out_full, lse_full

    def _record_stats(
        self,
        route: str,
        step_idx: int,
        layer_idx: int,
        actual_density: float,
        min_head_density: float,
        *,
        step_jump: bool,
        head_densities: Optional[Tensor] = None,
    ) -> None:
        info: dict[str, Any] = {
            "route": route,
            "step": int(step_idx),
            "layer": int(layer_idx),
            "actual_density": round(float(actual_density), 5),
            "min_head_density": round(float(min_head_density), 5),
            "step_jump": bool(step_jump),
        }
        if head_densities is not None and (not head_densities.is_cuda or self.record_telemetry):
            info["head_densities"] = [round(float(x), 5) for x in head_densities.detach().float().cpu().flatten().tolist()]
            info["actual_density"] = round(float(sum(info["head_densities"]) / max(1, len(info["head_densities"]))), 5)
            info["min_head_density"] = round(float(min(info["head_densities"])), 5)
        self.last_call_stats = info
        if self.record_telemetry:
            self.telemetry.append(info)


def install_sparse_magi2(
    magi2_mod: Any,
    sparse_cfg: SparseConfig | dict[str, Any],
    *,
    model: Optional[nn.Module] = None,
) -> SM120SparseEngine:
    """Install SM120 Sparse Attention onto `inference.model.magi2` (supports Ulysses & `handles_dist=True` L4!)."""
    if getattr(magi2_mod, "_rba_sparse_installed", False):
        uninstall_sparse_magi2(magi2_mod)

    cfg = sparse_cfg if isinstance(sparse_cfg, SparseConfig) else SparseConfig.from_dict(sparse_cfg)
    engine = SM120SparseEngine(cfg)

    p_mod = magi2_mod.parallel
    saved: dict[str, Any] = {
        "Magi2Transformer.forward": magi2_mod.Magi2Transformer.forward,
        "Attention.forward": magi2_mod.Attention.forward,
        "attention_with_sinks": magi2_mod.attention_with_sinks,
    }

    bf16_mods = _find_bf16_mods()
    saved["bf16_mods_saved"] = [
        (bm, bm.fast_attention_with_sinks, bm._run_raw_attn_lse) for bm in bf16_mods
    ]

    w2_mod = _find_w2_mod()
    if w2_mod is not None:
        saved["w2_mod"] = w2_mod
        saved["w2.w2_run_raw_attn_lse"] = w2_mod.w2_run_raw_attn_lse
        w2_mod._SPARSE_ORIG_W2_RAW_LSE = w2_mod.w2_run_raw_attn_lse

    dp_mod = sys.modules.get("inference.pipeline.data_proxy")
    if dp_mod is not None and hasattr(dp_mod, "Sequence"):
        saved["Sequence.forward"] = dp_mod.Sequence.forward
        orig_seq_fwd = dp_mod.Sequence.forward

        def sparse_seq_forward(seq_self: Any, net: Any, video: Tensor, video_t: Tensor, audio: Tensor, audio_t: float):
            if engine._explicit_step is None:
                engine.infer_step_from_audio_t(audio_t)
            return orig_seq_fwd(seq_self, net, video, video_t, audio, audio_t)

        dp_mod.Sequence.forward = sparse_seq_forward

    if model is not None and hasattr(model, "block") and hasattr(model.block, "layers"):
        for idx_l, lyr in enumerate(model.block.layers):
            if hasattr(lyr, "attention"):
                lyr.attention._rba_sparse_layer_idx = idx_l
                lyr.attention._rba_layer_idx = idx_l

    orig_tf_fwd = saved["Magi2Transformer.forward"]
    orig_attn_fwd = saved["Attention.forward"]
    w6_l4_engine: Any = None

    @torch.no_grad()
    def sparse_transformer_forward(
        tf_self: Any,
        x: Tensor,
        text: Tensor,
        coords: Tensor,
        modality: Tensor,
        time_features: Tensor,
        valid: int,
    ) -> Tensor:
        if hasattr(tf_self, "block") and hasattr(tf_self.block, "layers"):
            n_l = len(tf_self.block.layers)
            if engine.cfg.num_layers != n_l:
                engine.cfg.num_layers = n_l
                engine._density_grids.clear()
            for idx_l, lyr in enumerate(tf_self.block.layers):
                if hasattr(lyr, "attention") and not hasattr(lyr.attention, "_rba_sparse_layer_idx"):
                    lyr.attention._rba_sparse_layer_idx = idx_l
                    lyr.attention._rba_layer_idx = idx_l

        if engine._explicit_step is not None:
            cur_step = engine._explicit_step
        elif dp_mod is not None and engine._last_step_seen >= 0:
            cur_step = engine._inferred_step
        else:
            cur_step = engine._auto_fwd_count % max(1, engine.cfg.num_steps)
            engine._auto_fwd_count += 1

        if w6_l4_engine is not None:
            w6_l4_engine.set_step(cur_step)

        engine._tls.in_fwd = True
        engine._tls.step_idx = cur_step
        engine._tls.layer_cursor = 0
        engine._tls.modality_global = modality
        engine._tls.valid = int(valid)
        engine._tls.total_rows = int(x.shape[0])
        try:
            return orig_tf_fwd(tf_self, x, text, coords, modality, time_features, valid)
        finally:
            engine._tls.in_fwd = False

    magi2_mod.Magi2Transformer.forward = sparse_transformer_forward

    def _next_step_and_layer(explicit_layer: Optional[int] = None) -> tuple[int, int]:
        step_i = int(
            engine._explicit_step
            if engine._explicit_step is not None
            else getattr(engine._tls, "step_idx", engine._inferred_step)
        )
        if explicit_layer is not None:
            return step_i, int(explicit_layer)
        cur_l = int(getattr(engine._tls, "layer_cursor", 0))
        engine._tls.layer_cursor = (cur_l + 1) % max(1, engine.cfg.num_layers)
        return step_i, cur_l

    def sparse_attention_with_sinks(
        q: Tensor, k: Tensor, v: Tensor, sinks: Tensor, valid: int, _upstream_fn: Any = None
    ) -> Tensor:
        s_total, h_loc, d_dim = q.shape
        if valid <= 0:
            return torch.zeros_like(q, memory_format=torch.contiguous_format)
        ws = p_mod.world_size()
        step_i, layer_i = _next_step_and_layer()
        mod_glob: Optional[Tensor] = getattr(engine._tls, "modality_global", None)
        q_mod = mod_glob[:valid] if (mod_glob is not None and mod_glob.numel() >= valid) else None

        cap_cb = getattr(engine, "kv_capture_hook", None)
        if cap_cb is not None:
            cap_cb(layer_i, 0, k[None, :valid], v[None, :valid])
        engine._tls.in_sinks_hook = True
        try:
            out_v, base_e_lse = engine.forward_raw_lse(
                q[None, :valid],
                k[None, :valid],
                v[None, :valid],
                step_idx=step_i,
                layer_idx=layer_i,
                q_modality=q_mod,
                k_modality=q_mod,
                world_size=ws,
            )
        finally:
            engine._tls.in_sinks_hook = False
        return apply_sinks_rescale(out_v, base_e_lse, sinks, s_total)

    # Always hook `attention_with_sinks` & `w2_run_raw_attn_lse` so standalone Ulysses & 1-GPU calls route cleanly
    magi2_mod.attention_with_sinks = lambda q, k, v, sinks, valid: sparse_attention_with_sinks(
        q, k, v, sinks, valid
    )
    for bm in bf16_mods:
        bm.fast_attention_with_sinks = sparse_attention_with_sinks

    if w2_mod is not None:
        orig_w2_raw = saved["w2.w2_run_raw_attn_lse"]

        def sparse_w2_run_raw_attn_lse(qv: Tensor, kv: Tensor, vv: Tensor, backend: str) -> tuple[Tensor, Tensor]:
            if getattr(engine._tls, "in_sinks_hook", False) or getattr(magi2_mod, "_rba_cache_compact_at", False):
                return orig_w2_raw(qv, kv, vv, backend)
            ws = p_mod.world_size()
            valid = qv.shape[1]
            step_i, layer_i = _next_step_and_layer()
            cap_cb = getattr(engine, "kv_capture_hook", None)
            if cap_cb is not None:
                cap_cb(layer_i, 0, kv, vv)
            mod_glob: Optional[Tensor] = getattr(engine._tls, "modality_global", None)
            q_mod = mod_glob[:valid] if (mod_glob is not None and mod_glob.numel() >= valid) else None
            engine._tls.in_sinks_hook = True
            try:
                out_v, base_e_lse = engine.forward_raw_lse(
                    qv, kv, vv,
                    step_idx=step_i, layer_idx=layer_i,
                    q_modality=q_mod, k_modality=q_mod, world_size=ws,
                )
            finally:
                engine._tls.in_sinks_hook = False
            mult = _get_w2_lse_mult(w2_mod)
            if mult != 1.0 and mult > 0.0:
                base_e_lse = base_e_lse / mult
            return out_v, base_e_lse

        w2_mod.w2_run_raw_attn_lse = sparse_w2_run_raw_attn_lse

    # 1-GPU zero-FP32-spike fused Attention.forward (eliminates ~28 GiB FP32 Q/K/RoPE + 7.5 GiB gate spike on 10s 720p!)
    def _single_gpu_sparse_attn_forward(attn_self: Any, x_in: Tensor, rope: Tensor, ctx: Any) -> Tensor:
        rows = x_in.shape[0]
        H, G, D = attn_self.num_heads_q, attn_self.num_heads_kv, attn_self.head_dim
        if rows == 0 or not x_in.is_cuda or x_in.dtype != torch.bfloat16:
            return orig_attn_fwd(attn_self, x_in, rope, ctx)

        dev = x_in.device
        w2_ops = getattr(magi2_mod, "_sm120_am_attn_ops", None)
        fast_glin = getattr(w2_mod, "_fast_grouped_linear", None) if w2_mod is not None else None
        no_grad = not torch.is_grad_enabled()

        if w2_ops is not None and no_grad and x_in.is_contiguous() and x_in.shape[1] == 6144:
            x_norm = w2_ops["prenorm"](attn_self, x_in, ctx)
            g = w2_ops["linear_g_into"](attn_self, x_norm, ctx, None, False)
        else:
            x_norm = attn_self.pre_norm(x_in, ctx.sizes)
            # Chunk linear_g(x.float()) at 16K rows so x.float() never allocates 5.6 GiB on 10s 720p!
            if rows > 16384 and attn_self.linear_g.weight is not None:
                g = torch.empty((rows, H), dtype=torch.float32, device=dev)
                if attn_self.linear_g.num_modality == 1:
                    wg = attn_self.linear_g.weight
                    for r0 in range(0, rows, 16384):
                        r1 = min(rows, r0 + 16384)
                        g[r0:r1] = F.linear(x_norm[r0:r1].float(), wg)
                else:
                    n_m = attn_self.linear_g.num_modality
                    wg_all = attn_self.linear_g.weight.view(n_m, H, -1)
                    c0 = 0
                    for m_i, sz in enumerate(ctx.sizes):
                        if sz <= 0:
                            continue
                        wm = wg_all[m_i]
                        for off in range(0, sz, 16384):
                            r0, r1 = c0 + off, c0 + min(sz, off + 16384)
                            g[r0:r1] = F.linear(x_norm[r0:r1].float(), wm)
                        c0 += sz
            else:
                g = attn_self.linear_g(x_norm.float(), ctx.sizes)

        qkv = fast_glin(attn_self.linear_qkv, x_norm, ctx.sizes) if fast_glin is not None else attn_self.linear_qkv(x_norm, ctx.sizes)
        del x_norm

        r_dim = int(rope.shape[-1])
        multi_qk = attn_self.q_norm.num_modality > 1
        m1 = int(ctx.sizes[0]) if multi_qk else 0
        m2 = int(ctx.sizes[0] + ctx.sizes[1]) if multi_qk else 0

        if _gpu_triton(qkv) and (H, G, D) == (64, 8, 128) and r_dim in (96, 128) and qkv.is_contiguous():
            q_loc = torch.empty((rows, 64, 128), dtype=torch.bfloat16, device=dev)
            k_loc = torch.empty((rows, 8, 128), dtype=torch.bfloat16, device=dev)
            v_loc = torch.empty((rows, 8, 128), dtype=torch.bfloat16, device=dev)
            _rms_rope_invperm_1gpu_kernel[(rows, 8)](
                qkv,
                attn_self.q_norm.weight.contiguous(),
                attn_self.k_norm.weight.contiguous(),
                ctx.inv_perm.contiguous(),
                rope.contiguous(),
                q_loc,
                k_loc,
                v_loc,
                m1,
                m2,
                EPS=attn_self.q_norm.eps,
                MULTI=multi_qk,
                R=r_dim,
                num_warps=4,
                enable_fp_fusion=False,
            )
            del qkv
        else:
            # 16K-row chunked fallback (zero 28 GiB FP32 spike even for non-standard shapes!)
            q_s, k_s, v_s = qkv.split([attn_self.q_size, attn_self.kv_size, attn_self.kv_size], dim=1)
            q_v = q_s.reshape(rows, H, D)
            k_v = k_s.reshape(rows, G, D)
            v_loc = v_s.reshape(rows, G, D)[ctx.inv_perm].contiguous()
            q_loc = torch.empty((rows, H, D), dtype=torch.bfloat16, device=dev)
            k_loc = torch.empty((rows, G, D), dtype=torch.bfloat16, device=dev)
            inv_p = ctx.inv_perm
            wq = attn_self.q_norm.weight
            wk = attn_self.k_norm.weight
            eps_qk = attn_self.q_norm.eps
            for r0 in range(0, rows, 16384):
                r1 = min(rows, r0 + 16384)
                src_i = inv_p[r0:r1]
                qc = q_v.index_select(0, src_i).float()
                kc = k_v.index_select(0, src_i).float()
                if multi_qk:
                    mi = (src_i >= m1).long() + (src_i >= m2).long()
                    wq_r = wq.view(-1, D)[mi].float().unsqueeze(1)
                    wk_r = wk.view(-1, D)[mi].float().unsqueeze(1)
                else:
                    wq_r = wq.float().view(1, 1, D)
                    wk_r = wk.float().view(1, 1, D)
                qc = qc * torch.rsqrt(qc.pow(2).mean(dim=-1, keepdim=True) + eps_qk) * wq_r
                kc = kc * torch.rsqrt(kc.pow(2).mean(dim=-1, keepdim=True) + eps_qk) * wk_r
                q_loc[r0:r1] = magi2_mod.apply_rope(qc, rope[r0:r1])
                k_loc[r0:r1] = magi2_mod.apply_rope(kc, rope[r0:r1])
            del qkv, q_s, k_s, v_s, q_v, k_v

        valid_a = int(ctx.valid)
        sinks_full = attn_self.sinks.float().contiguous()
        if valid_a <= 0:
            out_seq = torch.zeros((rows, H, D), dtype=x_in.dtype, device=dev)
            del q_loc, k_loc, v_loc
        elif w2_mod is not None and hasattr(w2_mod, "w2_run_raw_attn_lse"):
            try:
                backend = w2_mod.w2_select_attn_backend(
                    dev, bf16_mods[0] if bf16_mods else None, h_q=H, g_kv=G
                )
            except TypeError:
                backend = w2_mod.w2_select_attn_backend(dev, bf16_mods[0] if bf16_mods else None)
            out_v, raw_lse = w2_mod.w2_run_raw_attn_lse(
                q_loc[None, :valid_a], k_loc[None, :valid_a], v_loc[None, :valid_a], backend
            )
            del q_loc, k_loc, v_loc
            mult = _get_w2_lse_mult(w2_mod)
            lse_nat = raw_lse.float() * mult if mult != 1.0 else raw_lse.float()
            out_seq = apply_sinks_rescale(out_v, lse_nat, sinks_full, rows)
            del out_v, raw_lse, lse_nat
        else:
            out_seq = magi2_mod.attention_with_sinks(q_loc, k_loc, v_loc, sinks_full, valid_a)
            del q_loc, k_loc, v_loc

        if _gpu_triton(out_seq) and (H, D) == (64, 128) and out_seq.is_contiguous():
            y = torch.empty((rows, 8192), dtype=x_in.dtype, device=dev)
            _gate_perm_1gpu_kernel[(rows, 8)](out_seq, g.contiguous(), ctx.perm.contiguous(), y, num_warps=4)
            del out_seq, g
        else:
            y = torch.empty((rows, H * D), dtype=x_in.dtype, device=dev)
            perm_i = ctx.perm
            for r0 in range(0, rows, 16384):
                r1 = min(rows, r0 + 16384)
                oc = out_seq.index_select(0, perm_i[r0:r1]).float()
                gc = torch.sigmoid(g[r0:r1].float()).view(r1 - r0, H, 1)
                y[r0:r1] = (oc * gc).reshape(r1 - r0, H * D).to(x_in.dtype)
            del out_seq, g

        return fast_glin(attn_self.linear_proj, y, ctx.sizes) if fast_glin is not None else attn_self.linear_proj(y, ctx.sizes)

    # When `handles_dist=True` (`allgather_kv_bf16`, `allgather_kv_fp8`, `ring_kv`), hook `Attention.forward`
    # so `ws > 1` keeps Q local (`[rows_local, 64, 128]`) and exchanges ONLY 8-head KV over dual PCIe!
    # On `ws == 1`, ALWAYS use our zero-FP32-spike fused 1-GPU Attention.forward!
    if cfg.handles_dist:
        if (
            cfg.use_w6_kernels
            and _w6_l4 is not None
            and hasattr(_w6_l4, "L4GQACommEngine")
            and hasattr(_w6_l4, "L4SparseCommConfig")
        ):
            def _w6_l4_sparse_cb(
                q_loc: Tensor, k_chunk: Tensor, v_chunk: Tensor, _q_state: Any, l4_ctx: Any
            ) -> tuple[Tensor, Tensor]:
                mod_glob: Optional[Tensor] = getattr(engine._tls, "modality_global", None)
                q_st = int(l4_ctx.q_global_start)
                vq_l = int(l4_ctx.valid_q_local)
                kv_st = int(l4_ctx.kv_global_start)
                vk_l = int(l4_ctx.valid_kv)
                cap_cb = getattr(engine, "kv_capture_hook", None)
                if cap_cb is not None:
                    cap_cb(int(l4_ctx.layer_idx), kv_st, k_chunk, v_chunk)
                q_mod_l = (
                    mod_glob[q_st : q_st + vq_l]
                    if (mod_glob is not None and mod_glob.numel() >= q_st + vq_l)
                    else None
                )
                k_mod_l = (
                    mod_glob[kv_st : kv_st + vk_l]
                    if (mod_glob is not None and mod_glob.numel() >= kv_st + vk_l)
                    else None
                )
                hop_src = kv_st // max(1, int(l4_ctx.l_local)) if int(l4_ctx.ring_total) > 1 else 0
                return engine.forward_raw_lse(
                    q_loc,
                    k_chunk,
                    v_chunk,
                    step_idx=int(l4_ctx.step_idx),
                    layer_idx=int(l4_ctx.layer_idx),
                    hop_id=hop_src,
                    q_modality=q_mod_l,
                    k_modality=k_mod_l,
                    world_size=int(l4_ctx.world_size),
                )

            w6_l4_engine = _w6_l4.L4GQACommEngine(
                config=_w6_l4.L4SparseCommConfig(
                    comm_mode=cfg.l4_mode,
                    interleave_heads=True,
                    conserve_work=True,
                    overlap_comm=True,
                ),
                sparse_attn_fn=_w6_l4_sparse_cb,
            )
            engine._w6_l4_engine = w6_l4_engine

        def sparse_handles_dist_attn_forward(attn_self: Any, x_in: Tensor, rope: Tensor, ctx: Any) -> Tensor:
            ws = p_mod.world_size()
            if ws <= 1:
                return _single_gpu_sparse_attn_forward(attn_self, x_in, rope, ctx)
            if getattr(magi2_mod, "_rba_cache_compact_at", False):
                return orig_attn_fwd(attn_self, x_in, rope, ctx)

            if w6_l4_engine is not None and x_in.dtype == torch.bfloat16 and ws in (2, 4, 8):
                step_i, layer_i = _next_step_and_layer(getattr(attn_self, "_rba_sparse_layer_idx", None))
                w6_l4_engine.set_step(step_i)
                return w6_l4_engine.forward_attention(
                    attn_self, x_in, rope, ctx, magi2_mod=magi2_mod, layer_idx=layer_i
                )

            rk = p_mod.rank()
            rows = x_in.shape[0]
            H, G, D = attn_self.num_heads_q, attn_self.num_heads_kv, attn_self.head_dim
            if rows == 0:
                return orig_attn_fwd(attn_self, x_in, rope, ctx)

            w2_ops = getattr(magi2_mod, "_sm120_am_attn_ops", None)
            no_grad = not torch.is_grad_enabled()
            x_norm = (
                w2_ops["prenorm"](attn_self, x_in, ctx)
                if (w2_ops is not None and no_grad and x_in.is_cuda)
                else attn_self.pre_norm(x_in, ctx.sizes)
            )
            g = (
                w2_ops["linear_g_into"](attn_self, x_norm, ctx, None, False)
                if (w2_ops is not None and no_grad and x_in.is_cuda)
                else attn_self.linear_g(x_norm.float(), ctx.sizes)
            )
            qkv = attn_self.linear_qkv(x_norm, ctx.sizes)
            del x_norm

            q_s, k_s, v_s = qkv.split([attn_self.q_size, attn_self.kv_size, attn_self.kv_size], dim=1)
            del qkv
            q_loc = magi2_mod.apply_rope(attn_self.q_norm(q_s.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
            k_loc = magi2_mod.apply_rope(attn_self.k_norm(k_s.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
            v_loc = v_s.reshape(rows, G, D)[ctx.inv_perm].contiguous()
            del q_s, k_s, v_s

            start_row = rk * rows
            total_valid = int(ctx.valid)
            valid_q_loc = max(0, min(rows, total_valid - start_row))
            step_i, layer_i = _next_step_and_layer(getattr(attn_self, "_rba_sparse_layer_idx", None))
            mod_glob: Optional[Tensor] = getattr(engine._tls, "modality_global", None)
            q_mod_loc = (
                mod_glob[start_row : start_row + valid_q_loc]
                if (mod_glob is not None and mod_glob.numel() >= start_row + valid_q_loc)
                else None
            )

            sinks_full = attn_self.sinks.float().contiguous()  # [64] all Q heads locally!

            if cfg.l4_mode == "ring_kv":
                def _hop_fn(qv_h: Tensor, kv_h: Tensor, vv_h: Tensor, src_rk: int, src_st: int) -> tuple[Tensor, Tensor]:
                    vk_h = kv_h.shape[1]
                    k_mod_h = (
                        mod_glob[src_st : src_st + vk_h]
                        if (mod_glob is not None and mod_glob.numel() >= src_st + vk_h)
                        else None
                    )
                    return engine.forward_raw_lse(
                        qv_h, kv_h, vv_h,
                        step_idx=step_i, layer_idx=layer_i, hop_id=src_rk,
                        q_modality=q_mod_loc, k_modality=k_mod_h, world_size=ws,
                    )

                if valid_q_loc > 0:
                    o_valid, _ = ring_kv_exchange(
                        q_loc[:valid_q_loc].unsqueeze(0),
                        k_loc,
                        v_loc,
                        total_valid,
                        _hop_fn,
                        sinks=sinks_full,
                        comm_stream=engine.get_comm_stream(x_in.device),
                    )
                    out_seq = o_valid[0]
                    if valid_q_loc < rows:
                        out_seq = torch.cat([out_seq, out_seq.new_zeros((rows - valid_q_loc, H, D))], dim=0)
                else:
                    # Still participate in Ring-KV P2P collectives even if local shard were all padding!
                    _, _ = ring_kv_exchange(
                        q_loc[:0].unsqueeze(0), k_loc, v_loc, total_valid, _hop_fn,
                        sinks=None, comm_stream=engine.get_comm_stream(x_in.device),
                    )
                    out_seq = torch.zeros((rows, H, D), dtype=q_loc.dtype, device=q_loc.device)
            else:
                if cfg.l4_mode == "allgather_kv_fp8":
                    k_all, v_all = allgather_kv_fp8(k_loc, v_loc, use_w6=cfg.use_w6_kernels)
                else:
                    k_all, v_all = allgather_kv_bf16(k_loc, v_loc, use_w6=cfg.use_w6_kernels)
                del k_loc, v_loc

                if valid_q_loc > 0 and total_valid > 0:
                    k_mod_all = (
                        mod_glob[:total_valid]
                        if (mod_glob is not None and mod_glob.numel() >= total_valid)
                        else None
                    )
                    out_v, lse_v = engine.forward_raw_lse(
                        q_loc[:valid_q_loc].unsqueeze(0),
                        k_all[:total_valid].unsqueeze(0),
                        v_all[:total_valid].unsqueeze(0),
                        step_idx=step_i,
                        layer_idx=layer_i,
                        q_modality=q_mod_loc,
                        k_modality=k_mod_all,
                        world_size=ws,
                    )
                    out_seq = apply_sinks_rescale(out_v, lse_v, sinks_full, rows)
                else:
                    out_seq = torch.zeros((rows, H, D), dtype=q_loc.dtype, device=q_loc.device)
                del k_all, v_all

            del q_loc
            gate = torch.sigmoid(g.float()).view(rows, H, 1)
            gated = (out_seq[ctx.perm].float() * gate).reshape(rows, H * D).to(x_in.dtype)
            del out_seq, gate, g
            return attn_self.linear_proj(gated, ctx.sizes)

        sparse_handles_dist_attn_forward.handles_dist = True  # type: ignore[attr-defined]
        magi2_mod.Attention.forward = sparse_handles_dist_attn_forward
    else:
        def sparse_1gpu_or_orig_attn_forward(attn_self: Any, x_in: Tensor, rope: Tensor, ctx: Any) -> Tensor:
            if p_mod.world_size() <= 1:
                return _single_gpu_sparse_attn_forward(attn_self, x_in, rope, ctx)
            return orig_attn_fwd(attn_self, x_in, rope, ctx)

        magi2_mod.Attention.forward = sparse_1gpu_or_orig_attn_forward

    magi2_mod._rba_sparse_saved = saved
    magi2_mod._rba_sparse_engine = engine
    magi2_mod._rba_sparse_installed = True
    return engine


def uninstall_sparse_magi2(magi2_mod: Any) -> None:
    """Cleanly restore all hooks modified by `install_sparse_magi2`."""
    if _w6_l4 is not None and hasattr(_w6_l4, "clear_all_l4_comm_states"):
        try:
            _w6_l4.clear_all_l4_comm_states()
        except Exception:
            pass
    if _w6_kernels is not None and hasattr(_w6_kernels, "clear_sparse_workspace_pools"):
        try:
            _w6_kernels.clear_sparse_workspace_pools()
        except Exception:
            pass

    saved = getattr(magi2_mod, "_rba_sparse_saved", None)
    if not saved:
        magi2_mod._rba_sparse_installed = False
        return

    magi2_mod.Magi2Transformer.forward = saved["Magi2Transformer.forward"]
    magi2_mod.Attention.forward = saved["Attention.forward"]
    magi2_mod.attention_with_sinks = saved["attention_with_sinks"]

    for bm, orig_sinks_bm, orig_raw_bm in saved.get("bf16_mods_saved", []):
        bm.fast_attention_with_sinks = orig_sinks_bm
        bm._run_raw_attn_lse = orig_raw_bm

    w2_mod = saved.get("w2_mod") or _find_w2_mod()
    if w2_mod is not None and "w2.w2_run_raw_attn_lse" in saved:
        w2_mod.w2_run_raw_attn_lse = saved["w2.w2_run_raw_attn_lse"]
        if hasattr(w2_mod, "_SPARSE_ORIG_W2_RAW_LSE"):
            delattr(w2_mod, "_SPARSE_ORIG_W2_RAW_LSE")

    dp_mod = sys.modules.get("inference.pipeline.data_proxy")
    if dp_mod is not None and "Sequence.forward" in saved:
        dp_mod.Sequence.forward = saved["Sequence.forward"]

    eng = getattr(magi2_mod, "_rba_sparse_engine", None)
    if eng is not None:
        eng.reset_state()

    magi2_mod._rba_sparse_saved = None
    magi2_mod._rba_sparse_engine = None
    magi2_mod._rba_sparse_installed = False


__all__ = [
    "BlockSelection",
    "Refused",
    "SM120SparseEngine",
    "SideLayout",
    "SparseConfig",
    "SparseEngineError",
    "W8S5_SKIP_STEPS",
    "allocate",
    "allgather_kv_bf16",
    "allgather_kv_fp8",
    "apply_sinks_rescale",
    "blocks_per_row",
    "budget",
    "build_open_l2_density_grid",
    "compute_cov_metric",
    "compute_dma_overlap_floor",
    "constant",
    "correct_tail_bias_",
    "cov_aligned_kmeans",
    "default_layer_factors",
    "default_step_factors",
    "floored_cross_head_kkt_select",
    "fp8_gqa_matmul",
    "fp8_row_quant",
    "fused_k_block_stats_fp8_dispatch",
    "fused_q_prototypes_fp8_dispatch",
    "gather_kv_extra_sm120_dispatch",
    "install_sparse_magi2",
    "layer_set",
    "per_row",
    "query_prototypes",
    "ring_kv_exchange",
    "run_dense_raw_attn_lse",
    "score_subq_2proto_fp8_dispatch",
    "tokens_per_row",
    "tour_order_centroids_mahal",
    "uninstall_sparse_magi2",
]
