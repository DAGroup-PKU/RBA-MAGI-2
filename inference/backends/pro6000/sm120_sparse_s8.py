# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Production Single-GPU RTX PRO 6000 (SM120) Optional Sparse `d=0.20` + `S8` Interval Cache Integration.

Exposes a clean context-manager API for `SingleCardPro6000Pipeline` (`--pro6000-sparse d20` and
`--pro6000-step-cache s8`, both opt-in with lossless Dense NVFP4 as default):
  1. 100% Bit-Deterministic 1-GPU Zero-Comm Sparse `d=0.20` (`comm_mode="none"`, zero-sort 2-pass Triton
     Floored Cross-Head KKT, fused BF16 Q/K RMSNorm+RoPE+inv_perm and gate+perm kernels eliminating the
     28 GiB 10s 720p FP32 spike).
  2. Interval-Cached `S8` Schedule (`Fn=2, Bn=2` on steps `{5,6,8,9,10,12,13,14}`, 352/640 video blocks)
     with main-stream ordered FP8 E4M3 Video KV offload + reusable 3-buffer pageable CPU residual pool
     (keeping 5s 720p peak VRAM <= 73 GiB and Host RAM HWM <= 53 GiB in `nvme_64g` mode, fully reclaiming
     memory via `munmap` on exit).
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
from pathlib import Path
from typing import Any, Iterator, Optional


# Frozen Pareto-optimal single-GPU `d=0.20` configuration (`d20_ring_kv_beta_kbias_0p50_bivtn`, `comm_mode="none"`)
SPARSE_D20_SINGLE_GPU_PRESET: dict[str, Any] = {
    "density": 0.20,
    "l4_mode": "ring_kv",
    "comm_mode": "none",
    "main_precision": "bf16",
    "subq_fp8": True,
    "head_lpt": True,
    "block_k": 128,
    "partition_mode": "cov_kmeans",
    "k_q_clusters": 512,
    "k_k_clusters": 512,
    "km_cold_iters": 10,
    "km_warm_iters": 1,
    "km_update_every": 2,
    "km_warm_sub_iters": 1,
    "cache_cov_on_reuse": True,
    "subq_mode": "pc",
    "pc_iters": 1,
    "gqa_shared_routing": False,
    "kkt_global": True,
    "kkt_cross_head": True,
    "kkt_cross_vnorm": True,
    "d_head_min": 0.18,
    "d_cap_max": 0.85,
    "beta_kbias": 0.50,
    "tail_mode": "trunc_normal",
    "tail_alpha": 1.0,
    "tn_c_sig": 1.5,
    "tn_bivar": True,
    "tn_rho": 1.0,
    "dense_non_video": True,
    "open_l2": True,
    "num_steps": 16,
    "num_layers": 40,
    "dense_steps": 2,
    "dense_layers": (0, 39),
    "protect_boundary_layers": True,
    "step_cache_mode": "0",
    "use_w6_kernels": True,
}


def _import_sparse_engine_module() -> Any:
    for mod_name in (
        f"{__package__}.rba_sm120_sparse_engine" if __package__ else "",
        "inference.backends.pro6000.rba_sm120_sparse_engine",
        "rba_sm120_sparse_engine",
    ):
        if not mod_name:
            continue
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
    raise ImportError(
        "Could not locate `rba_sm120_sparse_engine` (checked `inference.backends.pro6000` and top-level `sys.path`)."
    )


def _import_interval_cache_module() -> Any:
    for mod_name in (
        f"{__package__}.magi_pro6000_interval_cache" if __package__ else "",
        "inference.backends.pro6000.magi_pro6000_interval_cache",
        "magi_pro6000_interval_cache",
    ):
        if not mod_name:
            continue
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
    raise ImportError(
        "Could not locate `magi_pro6000_interval_cache` (checked `inference.backends.pro6000` and top-level `sys.path`)."
    )


def load_sparse_d20_config(
    winners_json: Optional[str | Path] = None,
    overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Load the verified single-GPU `d=0.20` sparse config (optionally seeded from a Pareto winners JSON)."""
    cfg = dict(SPARSE_D20_SINGLE_GPU_PRESET)
    if winners_json is not None:
        wp = Path(winners_json)
        if wp.is_file():
            sw = json.loads(wp.read_text(encoding="utf-8"))
            tier_rec = sw.get("winners_by_tier", {}).get("0.20", {})
            if isinstance(tier_rec, dict) and not isinstance(tier_rec.get("config"), dict):
                tier_rec = tier_rec.get("0") or next(iter(tier_rec.values()), {})
            if isinstance(tier_rec, dict) and isinstance(tier_rec.get("config"), dict):
                cfg.update(tier_rec["config"])
    cfg["comm_mode"] = "none"
    cfg["step_cache_mode"] = "0"
    if overrides:
        cfg.update(overrides)
    return cfg


def install_single_gpu_sparse_d20(
    magi2_mod: Any,
    model: Any,
    *,
    sparse_cfg: Optional[dict[str, Any]] = None,
    winners_json: Optional[str | Path] = None,
) -> Any:
    """Install 1-GPU zero-comm deterministic Sparse `d=0.20` onto `inference.model.magi2`."""
    sp_mod = _import_sparse_engine_module()
    cfg = dict(sparse_cfg) if sparse_cfg is not None else load_sparse_d20_config(winners_json)
    cfg.setdefault("comm_mode", "none")
    cfg.setdefault("step_cache_mode", "0")
    return sp_mod.install_sparse_magi2(magi2_mod, cfg, model=model)


def uninstall_single_gpu_sparse_d20(magi2_mod: Any) -> None:
    """Cleanly restore all hooks installed by `install_single_gpu_sparse_d20`."""
    sp_mod = _import_sparse_engine_module()
    sp_mod.uninstall_sparse_magi2(magi2_mod)


@contextmanager
def pro6000_sparse_s8_context(
    magi2_mod: Any,
    model: Any,
    seq: Any,
    *,
    sparse_d20: bool = True,
    cache_mode: str = "s8",
    sparse_cfg: Optional[dict[str, Any]] = None,
    winners_json: Optional[str | Path] = None,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    steps: int = 16,
    stats_out: Optional[dict[str, Any]] = None,
) -> Iterator[dict[str, Any]]:
    """Unified context manager for single-GPU RTX PRO 6000 `--sparse-d20` + `--cache s8` denoising.

    Supports any combination of:
      - `sparse_d20 in {False, True}`
      - `cache_mode in {"none", "off", "0", "s8", "S8", "W", "S1_352", ...}`

    Automatically manages hook ordering (Sparse installed first, Interval Cache stacked on top),
    resets sparse warm-start cluster states per clip, and guarantees full hook/VRAM/Host-RAM cleanup on exit.
    """
    norm_cache = (cache_mode or "none").strip()
    use_cache = norm_cache.lower() not in ("", "none", "off", "0", "false", "b")

    sp_eng = None
    sp_mod = None
    ctx_state: dict[str, Any] = {
        "sparse_engine": None,
        "cache_state": None,
        "sparse_d20": bool(sparse_d20),
        "cache_mode": norm_cache if use_cache else "none",
    }

    if sparse_d20:
        sp_mod = _import_sparse_engine_module()
        cfg = dict(sparse_cfg) if sparse_cfg is not None else load_sparse_d20_config(winners_json)
        cfg["comm_mode"] = "none"
        cfg["step_cache_mode"] = "0"
        cfg["num_steps"] = int(steps)
        sp_eng = sp_mod.install_sparse_magi2(magi2_mod, cfg, model=model)
        sp_eng.reset_state()
        ctx_state["sparse_engine"] = sp_eng

    try:
        if not use_cache:
            yield ctx_state
        else:
            ic_mod = _import_interval_cache_module()
            depth = len(model.block.layers)
            catalog = ic_mod.build_stage1_catalog(depth=depth, steps=int(steps))
            cand_key = norm_cache.upper() if norm_cache.upper() in catalog else norm_cache
            if cand_key not in catalog:
                raise ValueError(f"Unsupported cache_mode={cache_mode!r}; available: {sorted(catalog.keys())}")
            cand = catalog[cand_key]
            with ic_mod.install_pro6000_interval_cache(
                magi2_mod,
                model,
                seq,
                cand,
                video_shift=video_shift,
                audio_shift=audio_shift,
                stats_out=stats_out,
            ) as cstate:
                ctx_state["cache_state"] = cstate
                yield ctx_state
    finally:
        if sp_mod is not None:
            sp_mod.uninstall_sparse_magi2(magi2_mod)


__all__ = [
    "SPARSE_D20_SINGLE_GPU_PRESET",
    "install_single_gpu_sparse_d20",
    "load_sparse_d20_config",
    "pro6000_sparse_s8_context",
    "uninstall_single_gpu_sparse_d20",
]
