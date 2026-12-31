"""Single-Card 96 GiB RTX PRO 6000 (Blackwell SM120) 40-Layer 482B MAGI-2 Inference Engine.

Provides two explicit Host DRAM / NVMe execution modes for running the full 40-layer, 482B-parameter
`DAGroup-PKU/RBA-MAGI-2-NVFP4` (`277.81 GiB`) model on a single 96 GiB RTX PRO 6000 GPU:

  1. `dram_mode="in_memory"` (Full In-Memory / Zero-NVMe Mode):
     - Zero disk or NVMe I/O during denoising.
     - Keeps `34.81 GiB` BF16/FP32 non-experts + `resident` MoE layers (`resident * 6.75 GiB`) on GPU,
       and pins 100% of the remaining `(36 - resident)` NVFP4 MoE layers (`229.5 GiB` at `resident=2`)
       in Pinned Host DRAM (`pin_memory=True`), streaming 512-expert sub-shards (`1.6875 GiB`) over
       PCIe Gen5 async H2D DMA overlapped with SM120 Tensor Core compute.
     - Recommended for hosts with >= 256 GiB system RAM.

  2. `dram_mode="nvme_64g"` (64 GiB Host DRAM + Direct NVMe Streaming Mode):
     - Designed for 64 GiB Host DRAM workstations (`<= 28 GiB` peak Host RSS, zero swap).
     - Enforces a strict 3-stage sequential lifecycle (`Stage 1: Qwen3.5-27B Encode -> unload` ->
       `Stage 2: 40L 482B NVFP4 DiT Denoise -> unload` -> `Stage 3: Turbo-VAED + EAR_VAE Decode`)
       so the 54 GiB text encoder never co-resides in DRAM or VRAM with the 482B transformer.
     - Reads NVFP4 expert byte slices directly from `DAGroup-PKU/RBA-MAGI-2-NVFP4` `safetensors` shards
       on NVMe into a 3-slot (`3 x 1.6875 = 5.06 GiB`) Pinned Host DRAM ring via a background NVMe
       prefetch thread overlapped with a 2-slot (`3.38 GiB`) GPU PCIe H2D DMA ring and SM120 compute.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Optional

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from inference.common.magi2_config import Magi2Config
from inference.model import magi2 as m
from inference.model.ear_vae import AudioVAE
from inference.model.text_encoder import JointTextEncoder
from inference.model.turbo_vaed import get_turbo_vaed
from inference.model.vae2_2 import get_vae2_2
from inference.pipeline.data_proxy import References, Sequence
from inference.pipeline.pipeline import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    Request,
    _DECODE_CHUNK,
    _vae_input,
    denoise,
    latent_lengths,
    resizecrop,
    sample_noise,
    save_video,
    tail_frames,
)
from inference.pipeline.references import (
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)
from inference.prompt_enhancement import enhance_prompt
from inference.utils import print_rank_0

from .nvfp4_codec import (
    EXPERT_PACKED_BYTES,
    GiB,
    SafetensorsByteSlice,
    audit_part_sm120,
    close_cached_fds,
    expand_part_sm120,
    pack_part_sm120,
    parse_safetensors_slices,
    read_part_into_pinned_mt,
    read_slice_into_pinned,
)


def _host_mem_available_gib() -> float:
    avail_gib = 128.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_gib = float(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except Exception:
        pass
    for lim_p, cur_p, stat_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.stat"),
    ):
        try:
            if os.path.isfile(lim_p):
                raw_lim = Path(lim_p).read_text(encoding="utf-8").strip()
                if raw_lim.isdigit():
                    lim_b = int(raw_lim)
                    if 0 < lim_b < (1 << 50):
                        used_b = None
                        if os.path.isfile(stat_p):
                            st = {
                                p[0]: int(p[1])
                                for ln in Path(stat_p).read_text(encoding="utf-8").splitlines()
                                if len(p := ln.split()) == 2 and p[1].isdigit()
                            }
                            if "anon" in st:
                                used_b = st.get("anon", 0) + st.get("shmem", 0) + st.get("slab_unreclaimable", 0)
                            elif "total_rss" in st:
                                used_b = st.get("total_rss", 0) + st.get("total_shmem", 0)
                            elif "rss" in st:
                                used_b = st.get("rss", 0) + st.get("shmem", 0)
                            elif "cache" in st and os.path.isfile(cur_p):
                                cur_b = int(Path(cur_p).read_text(encoding="utf-8").strip())
                                used_b = max(0, cur_b - st.get("cache", 0))
                        if used_b is None and os.path.isfile(cur_p):
                            used_b = int(Path(cur_p).read_text(encoding="utf-8").strip())
                        if used_b is not None:
                            avail_gib = min(avail_gib, max(0.0, (lim_b - used_b) / float(GiB)))
        except Exception:
            pass
    return avail_gib


DEFAULT_NVFP4_HF_REPO = "DAGroup-PKU/RBA-MAGI-2-NVFP4"


def _is_nvfp4_dir(cand: Path) -> bool:
    return (cand / "model-00001-of-00037.safetensors").is_file() and (
        cand / "model.safetensors.index.json"
    ).is_file()


def resolve_nvfp4_checkpoint_dir(
    model_path: str,
    explicit_nvfp4_path: Optional[str] = None,
    *,
    auto_download: bool = False,
) -> Optional[Path]:
    """Locate a pre-quantized 37-shard `DAGroup-PKU/RBA-MAGI-2-NVFP4` checkpoint directory.

    When `auto_download=True` (default on PRO 6000 unless `MAGI2_NO_AUTO_DOWNLOAD=1`) and no local
    pre-quantized directory exists, rank 0 automatically downloads `DAGroup-PKU/RBA-MAGI-2-NVFP4`
    from Hugging Face into `--nvfp4-model-path` (or `<ckpt_root>/RBA-MAGI-2-NVFP4`).
    """
    candidates: list[Path] = []
    if explicit_nvfp4_path:
        candidates.append(Path(explicit_nvfp4_path))
    env_p = os.environ.get("MAGI2_NVFP4_MODEL_PATH", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    mp = Path(model_path)
    candidates.extend([
        mp,
        mp.parent / "RBA-MAGI-2-NVFP4",
        mp.parent / "MAGI-2-NVFP4",
        mp.parent / "base_nvfp4",
        mp.parent / "magi2_40l_nvfp4_sm120_v1",
    ])
    for cand in candidates:
        if _is_nvfp4_dir(cand):
            return cand

    if not auto_download or os.environ.get("MAGI2_NO_AUTO_DOWNLOAD", "0") == "1":
        return None

    repo_id = os.environ.get("MAGI2_NVFP4_HF_REPO", DEFAULT_NVFP4_HF_REPO).strip() or DEFAULT_NVFP4_HF_REPO
    target_dir = (
        Path(explicit_nvfp4_path)
        if explicit_nvfp4_path
        else (Path(env_p) if env_p else mp.parent / "RBA-MAGI-2-NVFP4")
    )

    from inference.infra import parallel

    dl_err: Optional[str] = None
    if parallel.is_main():
        try:
            from huggingface_hub import snapshot_download

            target_dir.mkdir(parents=True, exist_ok=True)
            print_rank_0(
                f"[pro6000] Local NVFP4 checkpoint not found; auto-downloading "
                f"https://huggingface.co/{repo_id} -> {target_dir} "
                f"(set MAGI2_NO_AUTO_DOWNLOAD=1 to disable) ..."
            )
            snapshot_download(repo_id=repo_id, local_dir=str(target_dir))
        except Exception as exc:
            dl_err = f"{type(exc).__name__}: {exc}"
    if parallel.world_size() > 1 and torch.distributed.is_initialized():
        parallel.barrier()

    if _is_nvfp4_dir(target_dir):
        return target_dir

    if (mp / "model.safetensors.index.json").is_file() or any(mp.glob("*.safetensors")):
        print_rank_0(
            f"[pro6000] Warning: auto-download of {repo_id} did not complete ({dl_err}); "
            f"falling back to online NVFP4 quantization from {mp}."
        )
        return None

    raise RuntimeError(
        f"Failed to locate or auto-download {repo_id} into {target_dir} ({dl_err}). "
        f"Download manually with: hf download {repo_id} --local-dir {target_dir}"
    )


def resolve_audio_latent_stats_path(ec: Any, explicit_nvfp4_path: Optional[str] = None) -> str:
    """Locate `audio_latent_stats.safetensors` across `ec.audio_latent_stats_path` or `RBA-MAGI-2-NVFP4`."""
    configured = getattr(ec, "audio_latent_stats_path", None)
    if configured and os.path.isfile(configured):
        return str(configured)

    nvfp4_dir = resolve_nvfp4_checkpoint_dir(
        getattr(ec, "model_path", ""),
        explicit_nvfp4_path,
        auto_download=False,
    )
    candidates: list[Path] = []
    if nvfp4_dir is not None:
        candidates.append(nvfp4_dir / "audio_latent_stats.safetensors")
    if explicit_nvfp4_path:
        candidates.append(Path(explicit_nvfp4_path) / "audio_latent_stats.safetensors")
    env_p = os.environ.get("MAGI2_NVFP4_MODEL_PATH", "").strip()
    if env_p:
        candidates.append(Path(env_p) / "audio_latent_stats.safetensors")
    mp = Path(getattr(ec, "model_path", ""))
    candidates.extend([
        mp / "audio_latent_stats.safetensors",
        mp.parent / "RBA-MAGI-2-NVFP4" / "audio_latent_stats.safetensors",
        mp.parent / "MAGI-2-NVFP4" / "audio_latent_stats.safetensors",
        mp.parent / "base" / "audio_latent_stats.safetensors",
    ])
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return str(configured or candidates[0])


def _install_single_gpu_chunked_ops() -> None:
    """Chunk long-sequence (`L = 94K..229K`) single-GPU elementwise/norm/mHC intermediates so transient VRAM <= 2 GiB."""
    if getattr(m, "_rba_single_pro6000_chunked", False):
        return
    from . import single_pro6000_fast_ops
    if single_pro6000_fast_ops.install_fast_single_gpu_ops(m):
        return
    orig_rms = m.rms_norm
    orig_rope = m.apply_rope
    orig_pre = m.HyperConnection.pre
    orig_post = m.HyperConnection.post
    orig_mlp = m.MLP.forward

    class _SubCtx:
        __slots__ = ("sizes",)

        def __init__(self, sizes: list[int]) -> None:
            self.sizes = sizes

    def _chunked_mlp(self, x: torch.Tensor, ctx) -> torch.Tensor:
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

    def _chunked_rms(x: torch.Tensor, weight: Optional[torch.Tensor], sizes: list[int], eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        if x.ndim in (2, 3) and x.shape[0] > 32768:
            d_last = x.shape[-1]
            if weight is None or weight.numel() == d_last:
                y = torch.empty_like(x, dtype=out_dtype)
                for r0 in range(0, x.shape[0], 32768):
                    r1 = min(x.shape[0], r0 + 32768)
                    y[r0:r1] = orig_rms(x[r0:r1], weight, [], eps, out_dtype)
                return y
            if sizes and sum(sizes) == x.shape[0]:
                n_mod = len(sizes)
                if weight.numel() == n_mod * d_last:
                    w_mod = weight.view(n_mod, d_last)
                    y = torch.empty_like(x, dtype=out_dtype)
                    c0 = 0
                    for m_i, sz in enumerate(sizes):
                        if sz <= 0:
                            continue
                        w_i = w_mod[m_i]
                        for off in range(0, sz, 32768):
                            r0 = c0 + off
                            r1 = c0 + min(sz, off + 32768)
                            y[r0:r1] = orig_rms(x[r0:r1], w_i, [], eps, out_dtype)
                        c0 += sz
                    return y
        return orig_rms(x, weight, sizes, eps, out_dtype)

    def _chunked_pre(self, s: torch.Tensor, ctx):
        T_rows = s.shape[0]
        if T_rows <= 16384:
            return orig_pre(self, s, ctx)
        p_out = torch.empty((T_rows, self.n), dtype=s.dtype, device=s.device)
        r_out = torch.empty((T_rows, self.n, self.n), dtype=s.dtype, device=s.device)
        m_out = torch.empty((T_rows, s.shape[2]), dtype=s.dtype, device=s.device)
        c0 = 0
        for sz in (ctx.sizes if self.proj.num_modality > 1 else [T_rows]):
            for off in range(0, sz, 16384):
                sl = slice(c0 + off, c0 + min(sz, off + 16384))
                sub_len = sl.stop - sl.start
                if sub_len <= 0:
                    continue
                x_n = orig_rms(s[sl].flatten(1), None, [], 1e-6, torch.float32)
                if self.proj.num_modality == 1:
                    h = F.linear(x_n, self.proj.weight) + self.bias
                else:
                    m_i = 0 if c0 == 0 else (1 if c0 == ctx.sizes[0] else 2)
                    w_m = self.proj.weight.view(self.proj.num_modality, self.proj.out_features, self.proj.in_features)[m_i]
                    h = F.linear(x_n, w_m) + self.bias
                del x_n
                pre_g, post_g, res_g = h.split([self.n, self.n, self.n * self.n], dim=-1)
                del h
                mat = torch.softmax(res_g.view(sub_len, self.n, self.n), dim=-1) + self.EPS
                for _ in range(self.SINKHORN_ITERS):
                    mat = mat / (mat.sum(dim=-2, keepdim=True) + self.EPS)
                    mat = mat / (mat.sum(dim=-1, keepdim=True) + self.EPS)
                p_out[sl] = (2.0 * torch.sigmoid(post_g)).to(s.dtype)
                r_out[sl] = mat.to(s.dtype)
                m_out[sl] = torch.einsum("tn,tnc->tc", torch.sigmoid(pre_g).to(s.dtype).float(), s[sl].float()).to(s.dtype)
            c0 += sz
        return p_out, r_out, m_out

    def _chunked_post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if s.shape[0] <= 16384:
            return orig_post(s, out, h_post, h_res)
        res = torch.empty_like(s)
        for r0 in range(0, s.shape[0], 16384):
            r1 = min(s.shape[0], r0 + 16384)
            res[r0:r1] = orig_post(s[r0:r1], out[r0:r1], h_post[r0:r1], h_res[r0:r1])
        return res

    def _chunked_apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and x.shape[0] > 32768:
            y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
            for r0 in range(0, x.shape[0], 32768):
                r1 = min(x.shape[0], r0 + 32768)
                y[r0:r1] = orig_rope(x[r0:r1], rope[r0:r1])
            return y
        return orig_rope(x, rope)

    m.rms_norm = _chunked_rms
    m.apply_rope = _chunked_apply_rope
    m.HyperConnection.pre = _chunked_pre
    m.HyperConnection.post = staticmethod(_chunked_post)
    m.MLP.forward = _chunked_mlp
    m._rba_single_pro6000_chunked = True


def _select_interleaved_sids(n_total: int, n_resident: int, n_host_cache: int) -> tuple[set[int], set[int]]:
    """Evenly interleave zero-disk-IO layers (GPU-resident + Pinned Host RAM cache) across all `n_total` MoE layers."""
    n_resident = max(0, min(n_total, int(n_resident)))
    n_host_cache = max(0, min(n_total - n_resident, int(n_host_cache)))
    total_fast = n_resident + n_host_cache
    if total_fast == 0:
        return set(), set()

    fast_list: list[int] = []
    used: set[int] = set()
    for i in range(total_fast):
        idx = int(round(i * n_total / float(total_fast)))
        idx = max(0, min(n_total - 1, idx))
        while idx in used:
            idx = (idx + 1) % n_total
        used.add(idx)
        fast_list.append(idx)
    fast_list.sort()

    res_sids: set[int] = set()
    if n_resident > 0:
        for i in range(n_resident):
            pos = int(round(i * len(fast_list) / float(n_resident)))
            pos = max(0, min(len(fast_list) - 1, pos))
            while fast_list[pos] in res_sids:
                pos = (pos + 1) % len(fast_list)
            res_sids.add(fast_list[pos])

    host_sids = set(fast_list) - res_sids
    return res_sids, host_sids


class _HostRingSlot:
    __slots__ = ("buffers", "state", "key", "ready_ev", "dma_done_ev", "err", "gen")

    def __init__(self, buffers: list[list[torch.Tensor]]) -> None:
        self.buffers = buffers
        self.state = "FREE"  # FREE | LOADING | READY | IN_USE_H2D
        self.key: Optional[tuple[int, int]] = None
        self.ready_ev = threading.Event()
        self.dma_done_ev: Optional[torch.cuda.Event] = None
        self.err: Optional[BaseException] = None
        self.gen = 0


class _NVMePrefetchCoordinator:
    """Dedicated background NVMe/WekaFS prefetch coordinator with lazy-populated Pinned Host RAM hot-layer cache
    and an 8-thread zero-copy persistent-FD `libc.pread` pool.
    """

    def __init__(
        self,
        device: torch.device,
        moe_by_sid: dict[int, nn.Module],
        stream_order: list[tuple[int, int]],
        sample_gpu: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        *,
        host_cache_sids: Optional[set[int]] = None,
        n_ring: int = 6,
        num_io_threads: int = 8,
        chunk_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self.device = device
        self.moe_by_sid = moe_by_sid
        self.stream_order = stream_order
        self.order_index = {k: i for i, k in enumerate(stream_order)}
        self.n_ring = max(3, int(n_ring))
        self.num_io_threads = max(1, int(num_io_threads))
        self.chunk_bytes = max(1024 * 1024, int(chunk_bytes))

        self.slots: list[_HostRingSlot] = [
            _HostRingSlot([[torch.empty_like(z, device="cpu", pin_memory=True) for z in pair] for pair in sample_gpu])
            for _ in range(self.n_ring)
        ]

        # Bounded Pinned Host RAM hot-layer cache (populated lazily on Step 0 -> 0 init_s overhead, 55.5 GB/s H2D hits!).
        self._cache_bufs: dict[tuple[int, int], list[list[torch.Tensor]]] = {}
        self._cache_state: dict[tuple[int, int], str] = {}
        self._cache_ev: dict[tuple[int, int], threading.Event] = {}
        self._cache_err: dict[tuple[int, int], Optional[BaseException]] = {}
        cached_ok: set[int] = set()
        for sid in sorted(host_cache_sids or ()):
            layer_bufs: list[list[list[torch.Tensor]]] = []
            try:
                for _ in range(8):
                    layer_bufs.append(
                        [[torch.empty_like(z, device="cpu", pin_memory=True) for z in pair] for pair in sample_gpu]
                    )
            except RuntimeError as exc:
                print_rank_0(f"[pro6000-1gpu] Pinned host cache capped at {len(cached_ok)} layers ({exc})")
                del layer_bufs
                break
            cached_ok.add(sid)
            for p in range(8):
                k = (sid, p)
                self._cache_bufs[k] = layer_bufs[p]
                self._cache_state[k] = "EMPTY"
                self._cache_ev[k] = threading.Event()
                self._cache_err[k] = None
        self.host_cache_sids: set[int] = cached_ok

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: deque[tuple[int, int]] = deque()
        self._pending_set: set[tuple[int, int]] = set()
        self._gen = 0
        self._stop = False
        self._pread_pool = ThreadPoolExecutor(max_workers=self.num_io_threads, thread_name_prefix="pro6000_pread")
        self._thread = threading.Thread(target=self._run, name="pro6000_nvme_coord", daemon=True)
        self._thread.start()

    def prefetch_from_index(self, start_idx: int, count: Optional[int] = None) -> None:
        if not self.stream_order or start_idx >= len(self.stream_order):
            return
        target = self.n_ring if count is None else count
        with self._lock:
            active_ring = {s.key for s in self.slots if s.state in ("LOADING", "READY") and s.key is not None}
            added = 0
            changed = False
            i = start_idx
            n_ord = len(self.stream_order)
            while i < n_ord and added < target:
                key = self.stream_order[i]
                i += 1
                cst = self._cache_state.get(key)
                if cst == "READY":
                    continue  # Already resident in permanent Pinned Host RAM: skip to next disk-backed part!
                if cst == "LOADING" or key in active_ring or key in self._pending_set:
                    added += 1
                    continue
                self._pending.append(key)
                self._pending_set.add(key)
                added += 1
                changed = True
            if changed:
                self._cond.notify_all()

    def prefetch_ahead_of(self, key: tuple[int, int]) -> None:
        idx = self.order_index.get(key)
        if idx is not None:
            self.prefetch_from_index(idx + 1, self.n_ring)

    def try_acquire_ready(self, key: tuple[int, int]) -> Optional[tuple[list[list[torch.Tensor]], Optional[_HostRingSlot]]]:
        # Lock-free fast path for populated permanent Pinned Host RAM cache hits (Steps 1..15!).
        if self._cache_state.get(key) == "READY":
            err = self._cache_err[key]
            if err is not None:
                raise err
            return (self._cache_bufs[key], None)

        with self._lock:
            if key in self._cache_bufs:
                cst = self._cache_state[key]
                if cst == "READY":
                    err = self._cache_err[key]
                    if err is not None:
                        raise err
                    return (self._cache_bufs[key], None)
                if cst == "EMPTY" and key not in self._pending_set:
                    self._pending.appendleft(key)
                    self._pending_set.add(key)
                    self._cond.notify_all()
                return None

            for slot in self.slots:
                if slot.key == key and slot.state == "READY":
                    if slot.err is not None:
                        raise slot.err
                    return (slot.buffers, slot)
            in_loading = any(s.key == key and s.state == "LOADING" for s in self.slots)
            if not in_loading and key not in self._pending_set:
                self._pending.appendleft(key)
                self._pending_set.add(key)
                self._cond.notify_all()
            return None

    def acquire_blocking(self, key: tuple[int, int]) -> tuple[list[list[torch.Tensor]], Optional[_HostRingSlot]]:
        if self._cache_state.get(key) == "READY":
            err = self._cache_err[key]
            if err is not None:
                raise err
            return (self._cache_bufs[key], None)

        if key in self._cache_bufs:
            while True:
                with self._lock:
                    if self._stop:
                        raise RuntimeError("NVMePrefetchCoordinator stopped")
                    cst = self._cache_state[key]
                    if cst == "READY":
                        err = self._cache_err[key]
                        if err is not None:
                            raise err
                        return (self._cache_bufs[key], None)
                    if cst == "EMPTY":
                        if key in self._pending_set:
                            try:
                                self._pending.remove(key)
                            except ValueError:
                                pass
                        self._pending.appendleft(key)
                        self._pending_set.add(key)
                        self._cond.notify_all()
                    ev = self._cache_ev[key]
                ev.wait(timeout=0.05)

        while True:
            wait_ev: Optional[threading.Event] = None
            with self._lock:
                if self._stop:
                    raise RuntimeError("NVMePrefetchCoordinator stopped")
                for slot in self.slots:
                    if slot.key == key:
                        if slot.state == "READY":
                            if slot.err is not None:
                                raise slot.err
                            return (slot.buffers, slot)
                        if slot.state == "LOADING":
                            wait_ev = slot.ready_ev
                            break
                if wait_ev is None:
                    if key in self._pending_set:
                        try:
                            self._pending.remove(key)
                        except ValueError:
                            pass
                    self._pending.appendleft(key)
                    self._pending_set.add(key)
                    if all(s.state == "READY" for s in self.slots):
                        victim = min(self.slots, key=lambda s: s.gen)
                        victim.state = "FREE"
                        victim.key = None
                        victim.err = None
                    self._cond.notify_all()
                    self._cond.wait(timeout=0.05)
                    continue
            wait_ev.wait()

    def release_after_h2d(self, slot: _HostRingSlot, dma_ev: torch.cuda.Event) -> None:
        with self._lock:
            slot.dma_done_ev = dma_ev
            slot.state = "IN_USE_H2D"
            slot.key = None
            self._gen += 1
            slot.gen = self._gen
            self._cond.notify_all()

    def _pick_reclaimable_slot_locked(self) -> Optional[_HostRingSlot]:
        for slot in self.slots:
            if slot.state == "FREE":
                return slot
        in_use = [s for s in self.slots if s.state == "IN_USE_H2D"]
        if not in_use:
            return None
        for slot in in_use:
            if slot.dma_done_ev is None or slot.dma_done_ev.query():
                return slot
        return min(in_use, key=lambda s: s.gen)

    def _run(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.set_device(self.device)
        while True:
            slot: Optional[_HostRingSlot] = None
            is_cache_key = False
            key: Optional[tuple[int, int]] = None
            ev_wait: Optional[torch.cuda.Event] = None
            dst_bufs: Optional[list[list[torch.Tensor]]] = None

            with self._lock:
                while not self._stop:
                    if self._pending:
                        head = self._pending[0]
                        if head in self._cache_bufs:
                            cand = self._pending.popleft()
                            self._pending_set.discard(cand)
                            if self._cache_state[cand] in ("LOADING", "READY"):
                                continue
                            is_cache_key = True
                            key = cand
                            self._cache_state[cand] = "LOADING"
                            self._cache_err[cand] = None
                            self._cache_ev[cand].clear()
                            dst_bufs = self._cache_bufs[cand]
                            break
                        slot = self._pick_reclaimable_slot_locked()
                        if slot is not None:
                            cand = self._pending.popleft()
                            self._pending_set.discard(cand)
                            if any(s.key == cand and s.state in ("LOADING", "READY") for s in self.slots):
                                continue
                            key = cand
                            ev_wait = slot.dma_done_ev
                            slot.dma_done_ev = None
                            slot.state = "LOADING"
                            slot.key = key
                            slot.err = None
                            slot.ready_ev.clear()
                            self._gen += 1
                            slot.gen = self._gen
                            dst_bufs = slot.buffers
                            break
                    self._cond.wait(timeout=0.2)
                if self._stop:
                    return

            assert key is not None and dst_bufs is not None
            err: Optional[BaseException] = None
            try:
                if ev_wait is not None:
                    ev_wait.synchronize()
                sid, part_j = key
                tiles_entry = self.moe_by_sid[sid].tiles[part_j]
                read_part_into_pinned_mt(
                    tiles_entry,
                    dst_bufs,
                    self._pread_pool,
                    chunk_bytes=self.chunk_bytes,
                    num_workers=self.num_io_threads,
                )
            except BaseException as exc:
                err = exc

            with self._lock:
                if is_cache_key:
                    self._cache_err[key] = err
                    self._cache_state[key] = "READY"
                    self._cache_ev[key].set()
                else:
                    assert slot is not None
                    slot.err = err
                    slot.state = "READY"
                    slot.ready_ev.set()
                self._cond.notify_all()

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=10.0)
        self._pread_pool.shutdown(wait=True)
        self.slots.clear()
        self._cache_bufs.clear()
        self._cache_state.clear()
        self._cache_ev.clear()
        self._cache_err.clear()


class SingleCardNVFP4Engine:
    """40-layer 482B NVFP4 transformer runtime on 1x 96 GiB RTX PRO 6000 (`in_memory` or `nvme_64g`)."""

    def __init__(
        self,
        config: Magi2Config,
        device: torch.device,
        *,
        dram_mode: str = "auto",
        nvfp4_model_path: Optional[str] = None,
        nvme_cache_dir: Optional[str] = None,
        resident: Optional[int] = None,
        chunk_tokens: int = 16384,
    ) -> None:
        self.config = config
        self.device = device
        self.chunk_tokens = chunk_tokens

        # Install SM120 native attention/MoE/RMSNorm kernels first, then single-GPU long-seq chunked mHC guards
        from . import sm120_bf16
        sm120_bf16.install(m)
        _install_single_gpu_chunked_ops()

        avail_host_gib = _host_mem_available_gib()
        if dram_mode == "auto":
            resolved_dram = "in_memory" if avail_host_gib >= 260.0 else "nvme_64g"
        elif dram_mode in ("in_memory", "nvme_64g"):
            resolved_dram = dram_mode
        else:
            raise ValueError(f"Unsupported dram_mode={dram_mode!r}; expected 'auto', 'in_memory', or 'nvme_64g'")
        self.dram_mode = resolved_dram

        free_b, total_b = torch.cuda.mem_get_info(device)
        cap_gib = (min(free_b, total_b) / GiB) - 6.0
        max_res = max(0, min(35, math.floor((cap_gib - 44.0) / 6.75)))
        env_res = os.environ.get("MAGI2_RESIDENT_MOE_LAYERS", "").strip()
        if resident is not None:
            req_res = int(resident)
        elif env_res:
            req_res = int(env_res)
        else:
            # Automatically scale GPU resident MoE layers when native NVFP4 MoE and fused 1-GPU
            # attention / in-place mHC post-mix are present; keep conservative default for 10s VRAM headroom.
            has_w2_nvfp4 = (Path(__file__).resolve().parent / "single_pro6000_moe_compute.py").is_file()
            try:
                from . import sm120_attn_mhc as _am
                has_w3_fused = hasattr(_am, "mhc_post_mix_inplace_sm120") or hasattr(_am, "rms_rope_qkv_split_sm120")
            except Exception:
                has_w3_fused = False
            if has_w2_nvfp4 and has_w3_fused:
                req_res = 5
            elif has_w2_nvfp4 or has_w3_fused:
                req_res = 3
            else:
                req_res = 2
        self.resident = max(0, min(req_res, max_res))

        self._n_ring = max(3, int(os.environ.get("MAGI2_HOST_RING_SLOTS", "6")))
        self._num_io_threads = max(1, int(os.environ.get("MAGI2_NVME_THREADS", "8")))
        self._chunk_mib = max(1, int(os.environ.get("MAGI2_NVME_CHUNK_MIB", "16")))

        if self.dram_mode == "nvme_64g":
            ring_gib = self._n_ring * 0.84375
            # Cap default pinned (cache + ring) <= 26.0 GiB (3 hot layers + 6-slot ring = 25.3 GiB) so both
            # 5s & 10s Dense AND 5s & 10s Sparse+S8 (which adds up to ~17 GiB FP8 Video KV on 10s) stay
            # safely below 54 GiB VmRSS on 64 GiB workstations while 100% hiding NVMe latency.
            max_cache_gib = min(26.0 - ring_gib, max(0.0, avail_host_gib - 22.0 - ring_gib))
            auto_hc = min(36 - self.resident, max(0, math.floor(max_cache_gib / 6.75)))
            env_gb = os.environ.get("MAGI2_HOST_CACHE_GB", "").strip()
            env_hc = os.environ.get("MAGI2_HOST_CACHE_LAYERS", "").strip()
            if env_gb:
                gb_budget = max(0.0, float(env_gb))
                self.host_cache_layers = min(36 - self.resident, max(0, math.floor(gb_budget / 6.75)))
            elif env_hc:
                self.host_cache_layers = min(36 - self.resident, max(0, int(env_hc)))
            else:
                self.host_cache_layers = auto_hc
        else:
            self.host_cache_layers = 0
            req_host_gib = (36 - self.resident) * 6.75 + 16.0
            if avail_host_gib < req_host_gib:
                raise RuntimeError(
                    f"--dram-mode in_memory requires ~{req_host_gib:.1f} GiB available Host DRAM "
                    f"(detected {avail_host_gib:.1f} GiB). Use --dram-mode nvme_64g for 64G/128G DRAM hosts."
                )

        self._avail_host_gib = avail_host_gib
        self.resident_sids, self.host_cache_sids = _select_interleaved_sids(36, self.resident, self.host_cache_layers)
        self._prefetch_coord: Optional[_NVMePrefetchCoordinator] = None
        self._prefetch_hooks: list[Any] = []
        self._temp_nvme_dir: Optional[Path] = None
        self.model, self._moe_list = self._load_transformer(nvfp4_model_path, nvme_cache_dir)

    def close(self) -> None:
        for h in self._prefetch_hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._prefetch_hooks.clear()
        if self._prefetch_coord is not None:
            self._prefetch_coord.close()
            self._prefetch_coord = None
        close_cached_fds()
        if self._temp_nvme_dir is not None and self._temp_nvme_dir.exists():
            shutil.rmtree(self._temp_nvme_dir, ignore_errors=True)
            self._temp_nvme_dir = None
        self.model = None  # type: ignore[assignment]
        self._moe_list.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_transformer(
        self,
        nvfp4_model_path: Optional[str],
        nvme_cache_dir: Optional[str],
    ) -> tuple[m.Magi2Transformer, list[tuple[nn.Module, int]]]:
        dev = self.device
        ec = self.config.evaluation_config
        offline_dir = resolve_nvfp4_checkpoint_dir(ec.model_path, nvfp4_model_path, auto_download=True)

        print_rank_0(
            f"[pro6000-1gpu] Initializing 40L 482B NVFP4 engine: dram_mode={self.dram_mode}, "
            f"resident_moe_layers={self.resident}/36, source={'offline:' + str(offline_dir) if offline_dir else 'online_pack:' + ec.model_path}"
        )

        with torch.device("meta"):
            net = m.Magi2Transformer(self.config.arch_config)

        moe_list: list[tuple[nn.Module, int]] = []
        for name, sub in net.named_modules():
            if isinstance(sub, m.MultiHeadMoE):
                sid = len(moe_list)
                l_idx = int(name.split(".")[2])
                moe_list.append((sub, l_idx))
                sub.sid = sid
                sub.layer_idx = l_idx
                if "W_gate_up" in sub._parameters:
                    del sub._parameters["W_gate_up"]
                if "W_down" in sub._parameters:
                    del sub._parameters["W_down"]
                sub.W_gate_up = None
                sub.W_down = None
                sub.tiles = [[None, None] for _ in range(8)]
        assert len(moe_list) == 36

        net.to_empty(device=dev)
        net.reset_buffers()
        states = net.state_dict()

        t0 = time.perf_counter()
        packed_bytes = 0

        if offline_dir is not None:
            off_idx = json.loads((offline_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            ne_path = offline_dir / "model-00001-of-00037.safetensors"
            with safe_open(str(ne_path), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    if key in states:
                        src = sf.get_tensor(key)
                        states[key].copy_(src, non_blocking=True)
                        del src
            torch.cuda.synchronize(dev)

            load_pool: Optional[ThreadPoolExecutor] = None
            stage_bufs: Optional[list[list[list[torch.Tensor]]]] = None
            stage_ev: list[Optional[torch.cuda.Event]] = [None, None]
            if self.resident_sids or self.dram_mode == "in_memory":
                load_pool = ThreadPoolExecutor(max_workers=self._num_io_threads, thread_name_prefix="pro6000_init_io")
            try:
                for sub, l_idx in moe_list:
                    sid = sub.sid
                    shard_path = offline_dir / off_idx[f"block.layers.{l_idx}.mlp.moe_mlp.W_gate_up.part_0.qweight"]
                    slices = parse_safetensors_slices(shard_path)
                    if sid in self.resident_sids:
                        for part in range(8):
                            part_slices = [
                                (
                                    slices[f"block.layers.{l_idx}.mlp.moe_mlp.{fname}.part_{part}.qweight"],
                                    slices[f"block.layers.{l_idx}.mlp.moe_mlp.{fname}.part_{part}.scales_swizzled"],
                                )
                                for fname in ("W_gate_up", "W_down")
                            ]
                            if stage_bufs is None:
                                stage_bufs = [
                                    [
                                        [
                                            torch.empty(sl_m.shape, dtype=torch.uint8, pin_memory=True)
                                            for sl_m in pair_sl
                                        ]
                                        for pair_sl in part_slices
                                    ]
                                    for _ in range(2)
                                ]
                            s_slot = part % 2
                            if stage_ev[s_slot] is not None:
                                stage_ev[s_slot].synchronize()
                            read_part_into_pinned_mt(
                                part_slices,
                                stage_bufs[s_slot],
                                load_pool,
                                chunk_bytes=self._chunk_mib * 1024 * 1024,
                                num_workers=self._num_io_threads,
                            )
                            for f_idx, (pair_sl, pair_cpu) in enumerate(zip(part_slices, stage_bufs[s_slot])):
                                packed_bytes += pair_sl[0].byte_length + pair_sl[1].byte_length
                                sub.tiles[part][f_idx] = (
                                    pair_cpu[0].to(dev, non_blocking=True).contiguous(),
                                    pair_cpu[1].to(dev, non_blocking=True).contiguous(),
                                )
                            ev_s = torch.cuda.Event()
                            ev_s.record(torch.cuda.current_stream(dev))
                            stage_ev[s_slot] = ev_s
                        torch.cuda.synchronize(dev)
                    elif self.dram_mode == "in_memory":
                        # Zero-NVMe Full In-Memory Mode: 8-thread zero-copy pread straight into Pinned Host DRAM!
                        for part in range(8):
                            part_slices = [
                                (
                                    slices[f"block.layers.{l_idx}.mlp.moe_mlp.{fname}.part_{part}.qweight"],
                                    slices[f"block.layers.{l_idx}.mlp.moe_mlp.{fname}.part_{part}.scales_swizzled"],
                                )
                                for fname in ("W_gate_up", "W_down")
                            ]
                            dst_pairs = [
                                [torch.empty(sl_m.shape, dtype=torch.uint8, pin_memory=True) for sl_m in pair_sl]
                                for pair_sl in part_slices
                            ]
                            read_part_into_pinned_mt(
                                part_slices,
                                dst_pairs,
                                load_pool,
                                chunk_bytes=self._chunk_mib * 1024 * 1024,
                                num_workers=self._num_io_threads,
                            )
                            for f_idx, (pair_sl, pair_cpu) in enumerate(zip(part_slices, dst_pairs)):
                                packed_bytes += pair_sl[0].byte_length + pair_sl[1].byte_length
                                sub.tiles[part][f_idx] = (pair_cpu[0], pair_cpu[1])
                    else:
                        # 64G DRAM + NVMe Mode: parse ONLY the 8-KB safetensors header -> 0 GiB Host RAM, 0 temp files!
                        for f_idx, fname in enumerate(("W_gate_up", "W_down")):
                            for part in range(8):
                                pb = f"block.layers.{l_idx}.mlp.moe_mlp.{fname}.part_{part}"
                                q_sl = slices[f"{pb}.qweight"]
                                s_sl = slices[f"{pb}.scales_swizzled"]
                                packed_bytes += q_sl.byte_length + s_sl.byte_length
                                sub.tiles[part][f_idx] = (q_sl, s_sl)
            finally:
                del stage_bufs, stage_ev
                if load_pool is not None:
                    load_pool.shutdown(wait=True)
        else:
            # Online NVFP4 packing fallback when starting from BF16 `sand-ai/MAGI-2`
            base_root = Path(ec.model_path)
            index = json.loads((base_root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            mapping = {
                f"block.layers.{l_idx}.mlp.moe_mlp.{fname}": (sub, sub.sid, f_idx, l_idx)
                for sub, l_idx in moe_list
                for f_idx, fname in enumerate(("W_gate_up", "W_down"))
            }
            if self.dram_mode == "nvme_64g":
                cache_root = Path(nvme_cache_dir or os.environ.get("MAGI2_NVME_CACHE_DIR", "output/.nvfp4_nvme_cache"))
                cache_root.mkdir(parents=True, exist_ok=True)
                self._temp_nvme_dir = cache_root / f"run_{os.getpid()}"
                self._temp_nvme_dir.mkdir(parents=True, exist_ok=True)

            for filename in sorted(set(index.values())):
                with safe_open(str(base_root / filename), framework="pt", device="cpu") as sf:
                    for key in sf.keys():
                        if key not in mapping:
                            src = sf.get_tensor(key)
                            states[key].copy_(src, non_blocking=True)
                            del src
                        else:
                            sub, sid, f_idx, _ = mapping[key]
                            sl = sf.get_slice(key)
                            for part in range(8):
                                w_pair = pack_part_sm120(
                                    sl[512 * part : 512 * (part + 1)].contiguous(),
                                    pin=(sid not in self.resident_sids and self.dram_mode == "in_memory"),
                                    device=dev,
                                )
                                nb = sum(t.numel() for t in w_pair)
                                packed_bytes += nb
                                if sid in self.resident_sids or self.dram_mode == "in_memory":
                                    sub.tiles[part][f_idx] = w_pair
                                else:
                                    assert self._temp_nvme_dir is not None
                                    q_cpu = w_pair[0].cpu().contiguous()
                                    s_cpu = w_pair[1].cpu().contiguous()
                                    qp = self._temp_nvme_dir / f"s{sid:02d}_p{part}_f{f_idx}_q.bin"
                                    sp = self._temp_nvme_dir / f"s{sid:02d}_p{part}_f{f_idx}_s.bin"
                                    qp.write_bytes(q_cpu.numpy().tobytes())
                                    sp.write_bytes(s_cpu.numpy().tobytes())
                                    sub.tiles[part][f_idx] = (
                                        SafetensorsByteSlice(qp, 0, q_cpu.numel(), tuple(q_cpu.shape)),
                                        SafetensorsByteSlice(sp, 0, s_cpu.numel(), tuple(s_cpu.shape)),
                                    )
                                    del w_pair, q_cpu, s_cpu
                            del sl
                torch.cuda.synchronize(dev)

        assert packed_bytes == EXPERT_PACKED_BYTES, f"Expected {EXPERT_PACKED_BYTES} expert bytes, got {packed_bytes}"
        torch.cuda.empty_cache()
        print_rank_0(f"[pro6000-1gpu] Transformer ready in {time.perf_counter() - t0:.2f}s (dram_mode={self.dram_mode})")

        self._install_streaming_experts(net, moe_list)
        return net.eval(), moe_list

    def _install_streaming_experts(self, net: m.Magi2Transformer, moe_list: list[tuple[nn.Module, int]]) -> None:
        dev = self.device
        resident_sids = self.resident_sids
        chunk_tokens = self.chunk_tokens
        is_nvme_mode = self.dram_mode == "nvme_64g"

        def _to_gpu_once(pair_entry: Any) -> tuple[torch.Tensor, torch.Tensor]:
            a, b = pair_entry
            if isinstance(a, torch.Tensor):
                return (a.to(dev) if not a.is_cuda else a, b.to(dev) if not b.is_cuda else b)
            assert isinstance(a, SafetensorsByteSlice) and isinstance(b, SafetensorsByteSlice)
            qa = torch.empty(a.shape, dtype=torch.uint8, pin_memory=True)
            sb = torch.empty(b.shape, dtype=torch.uint8, pin_memory=True)
            read_slice_into_pinned(a, qa)
            read_slice_into_pinned(b, sb)
            return (qa.to(dev), sb.to(dev))

        sample_gpu = (_to_gpu_once(moe_list[0][0].tiles[0][0]), _to_gpu_once(moe_list[0][0].tiles[0][1]))
        audit_part_sm120(sample_gpu[0], dev)
        audit_part_sm120(sample_gpu[1], dev)

        gpu_slots = [
            [[torch.empty_like(z, device=dev) for z in pair] for pair in sample_gpu]
            for _ in range(2)
        ]

        moe_by_sid = {sub.sid: sub for sub, _ in moe_list}
        coord: Optional[_NVMePrefetchCoordinator] = None
        if is_nvme_mode:
            stream_order = [(sub.sid, p) for sub, _ in moe_list if sub.sid not in resident_sids for p in range(8)]
            coord = _NVMePrefetchCoordinator(
                dev,
                moe_by_sid,
                stream_order,
                sample_gpu,
                host_cache_sids=self.host_cache_sids,
                n_ring=self._n_ring,
                num_io_threads=self._num_io_threads,
                chunk_bytes=self._chunk_mib * 1024 * 1024,
            )
            self._prefetch_coord = coord
            self.host_cache_sids = coord.host_cache_sids
            self.host_cache_layers = len(coord.host_cache_sids)
            n_nvme_layers = len(stream_order) // 8 - self.host_cache_layers
            print_rank_0(
                f"[pro6000-1gpu] Async NVMe prefetcher armed: avail_host={self._avail_host_gib:.1f} GiB, "
                f"gpu_resident={sorted(resident_sids)} ({len(resident_sids)}), "
                f"host_cache={sorted(self.host_cache_sids)} ({self.host_cache_layers} x 6.75 = {self.host_cache_layers * 6.75:.2f} GiB pinned), "
                f"ring_slots={coord.n_ring} ({coord.n_ring * 0.84375:.2f} GiB pinned), "
                f"io_threads={coord.num_io_threads}, chunk_mib={self._chunk_mib}, nvme_layers={n_nvme_layers}/36"
            )
        del sample_gpu

        dma_stream = torch.cuda.Stream(device=dev)
        gpu_slot_free_ev: list[Optional[torch.cuda.Event]] = [None, None]
        h2d_done_ev: list[Optional[torch.cuda.Event]] = [None, None]
        preloaded_part0_sid = [-1]

        def _copy_to_gpu_slot(src_pairs: Any, g_slot: int, host_slot: Optional[_HostRingSlot], key: tuple[int, int]) -> None:
            with torch.cuda.stream(dma_stream):
                if gpu_slot_free_ev[g_slot] is not None:
                    dma_stream.wait_event(gpu_slot_free_ev[g_slot])
                for packed_pair, dst_pair in zip(src_pairs, gpu_slots[g_slot]):
                    for src_cpu, dst_gpu in zip(packed_pair, dst_pair):
                        dst_gpu.copy_(src_cpu, non_blocking=True)
                ev_gpu = torch.cuda.Event()
                ev_gpu.record(dma_stream)
                h2d_done_ev[g_slot] = ev_gpu
                if host_slot is not None and coord is not None:
                    coord.release_after_h2d(host_slot, ev_gpu)
            if coord is not None:
                coord.prefetch_ahead_of(key)

        def _enqueue_h2d(moe_sub: nn.Module, part_j: int, *, block: bool = True) -> bool:
            if moe_sub.sid in resident_sids:
                return True
            g_slot = part_j % 2
            key = (moe_sub.sid, part_j)
            if is_nvme_mode:
                assert coord is not None
                if block:
                    src_pairs, host_slot = coord.acquire_blocking(key)
                else:
                    res = coord.try_acquire_ready(key)
                    if res is None:
                        return False
                    src_pairs, host_slot = res
                _copy_to_gpu_slot(src_pairs, g_slot, host_slot, key)
                return True
            _copy_to_gpu_slot(moe_sub.tiles[part_j], g_slot, None, key)
            return True

        # Cross-layer prefetch hooks:
        # 1) Layer 0 pre-hook immediately fills the pinned host ring during dense layers 0..3 (~6s+ lead time!).
        if coord is not None and len(net.block.layers) > 0:
            def _layer0_pre_hook(_mod, _inp):
                coord.prefetch_from_index(0, coord.n_ring)

            self._prefetch_hooks.append(net.block.layers[0].register_forward_pre_hook(_layer0_pre_hook))

        # 2) Each streamed MoE layer pre-hook starts part_0 H2D before Attention + mHC (~1.5s lead time!).
        for sub, l_idx in moe_list:
            if sub.sid in resident_sids:
                continue

            def _make_moe_layer_hook(target_sub: nn.Module):
                def _pre_hook(_mod, _inp):
                    if preloaded_part0_sid[0] == target_sub.sid:
                        return
                    if _enqueue_h2d(target_sub, 0, block=False):
                        preloaded_part0_sid[0] = target_sub.sid
                    elif coord is not None:
                        idx0 = coord.order_index.get((target_sub.sid, 0))
                        if idx0 is not None:
                            coord.prefetch_from_index(idx0, coord.n_ring)

                return _pre_hook

            self._prefetch_hooks.append(net.block.layers[l_idx].register_forward_pre_hook(_make_moe_layer_hook(sub)))

        from .single_pro6000_moe_compute import (
            finish_moe_layer_sm120,
            prepare_moe_layer_sm120,
            run_moe_part_sm120,
        )

        def _single_pro6000_experts(moe_sub: nn.Module, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            is_on_gpu = moe_sub.sid in resident_sids
            if not is_on_gpu:
                if preloaded_part0_sid[0] == moe_sub.sid:
                    preloaded_part0_sid[0] = -1
                else:
                    _enqueue_h2d(moe_sub, 0, block=True)
            # Each (part j, chunk s0:s1) reads x[s0:s1, 2*j:2*j+2] once into gathered before writing
            # combined output back to the exact same slice; writing in-place saves 1.8 GiB (5s) / 3.5 GiB (10s)!
            y_out = x if not torch.is_grad_enabled() else torch.empty_like(x)
            cur_stream = torch.cuda.current_stream(dev)
            moe_ctx = prepare_moe_layer_sm120(moe_sub, x, probs, ids, dev)

            for j in range(8):
                g_slot = j % 2
                if not is_on_gpu and h2d_done_ev[g_slot] is not None:
                    cur_stream.wait_event(h2d_done_ev[g_slot])

                # Overlap H2D of `j + 1` immediately ONLY if already ready in pinned host RAM (zero main-thread stall!).
                next_enqueued = True
                if not is_on_gpu and j < 7:
                    next_enqueued = _enqueue_h2d(moe_sub, j + 1, block=False)

                wu_pair, wd_pair = moe_sub.tiles[j] if is_on_gpu else gpu_slots[g_slot]

                slot_marked = [False]

                def _mark_slot_free(slot_idx: int = g_slot) -> None:
                    if not is_on_gpu and not slot_marked[0]:
                        gpu_slot_free_ev[slot_idx] = cur_stream.record_event()
                        slot_marked[0] = True

                run_moe_part_sm120(
                    moe_ctx,
                    j,
                    wu_pair,
                    wd_pair,
                    y_out,
                    chunk_tokens,
                    on_weights_consumed=_mark_slot_free,
                )

                if not is_on_gpu:
                    if not slot_marked[0]:
                        gpu_slot_free_ev[g_slot] = cur_stream.record_event()
                    if not next_enqueued:
                        # GPU is already executing `part j`; wait for `part j + 1` NVMe read & enqueue H2D now!
                        _enqueue_h2d(moe_sub, j + 1, block=True)

            finish_moe_layer_sm120(moe_ctx)
            return y_out

        m.MultiHeadMoE._experts = _single_pro6000_experts


class SingleCardPro6000Pipeline:
    """Drop-in single-GPU `Magi2Pipeline` equivalent supporting `--dram-mode in_memory` and `--dram-mode nvme_64g`."""

    def __init__(
        self,
        config: Magi2Config,
        device: torch.device,
        *,
        dram_mode: str = "auto",
        nvfp4_model_path: Optional[str] = None,
        nvme_cache_dir: Optional[str] = None,
        resident: Optional[int] = None,
        sparse_mode: str = "off",
        step_cache: str = "off",
    ) -> None:
        self.config = config
        self.ec = config.evaluation_config
        self.device = device
        self.dram_mode = dram_mode
        self.nvfp4_model_path = nvfp4_model_path
        self.nvme_cache_dir = nvme_cache_dir
        self.resident = resident
        norm_sp = (sparse_mode or "off").strip().lower()
        norm_ca = (step_cache or "off").strip().lower()
        if norm_sp not in ("off", "none", "0", "false", "d20"):
            raise ValueError(f"Unsupported single-card PRO 6000 sparse_mode={sparse_mode!r}; expected 'off' or 'd20'")
        if norm_ca not in ("off", "none", "0", "false", "s8"):
            raise ValueError(f"Unsupported single-card PRO 6000 step_cache={step_cache!r}; expected 'off' or 's8'")
        self.sparse_d20 = norm_sp == "d20"
        self.step_cache = "s8" if norm_ca == "s8" else "off"

        avail_gib = _host_mem_available_gib()
        resolved = ("in_memory" if avail_gib >= 260.0 else "nvme_64g") if dram_mode == "auto" else dram_mode
        self.resolved_dram_mode = resolved
        # On a single 96 GiB GPU, Qwen3.5-27B (~54 GiB) and the 40L NVFP4 DiT (~52+ GiB) cannot
        # co-reside in VRAM simultaneously, so always run the clean 3-phase Encode -> Denoise -> Decode
        # lifecycle (while still keeping all offloaded MoE shards pinned in Host RAM in `in_memory` mode).
        self._keep_warm = False
        self._persistent_engine: Optional[SingleCardNVFP4Engine] = None
        self._text_encoder: Optional[JointTextEncoder] = None
        self._vae = None
        self._turbo_vae = None
        self._audio_vae: Optional[AudioVAE] = None

    @torch.no_grad()
    def _encode_one_condition(
        self,
        request: Request,
        text_encoder: JointTextEncoder,
        vae: Any,
        audio_vae: Optional[AudioVAE],
    ) -> tuple[dict[str, Any], int, int]:
        if request.resolution not in SIZES:
            raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")

        width, height = SIZES[request.resolution][request.aspect_ratio]
        groups = parse_groups(request.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        prompt = request.prompt
        if request.enhance_prompt and not groups:
            prompt = enhance_prompt(prompt, request.image)
            print_rank_0(f"[magi2] prompt enhanced ({len(prompt)} chars)")

        text = text_encoder.encode(prompt, groups).cpu()
        first_frame = None
        if request.image is not None:
            img = resizecrop(load_image(request.image), height, width).resize((width, height), Image.Resampling.LANCZOS)
            pix = (2.0 * torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1) - 1.0).to(
                self.device, torch.bfloat16
            )
            first_frame = vae.encode(pix[None, :, None].float())[0].cpu()

        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        ref_audios = []
        if audios:
            assert audio_vae is not None
            ref_audios = [
                audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                for path, own in zip(audios, own_track)
            ]
        ref_images = [vae.encode(_vae_input(prepare_reference_image(p), self.device))[0].cpu() for p in images]
        ref_videos = [vae.encode(_vae_input(prepare_reference_video(p), self.device))[0].cpu() for p in videos]
        return (
            {
                "text": text,
                "audio_parents": parents,
                "first_frame": first_frame,
                "ref_audios": ref_audios,
                "ref_images": ref_images,
                "ref_videos": ref_videos,
            },
            width,
            height,
        )

    @torch.no_grad()
    def _denoise_one(self, engine: SingleCardNVFP4Engine, request: Request, cond: dict[str, Any], width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
        dev, ec = self.device, self.ec
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        refs = References(
            audios=[t.to(dev) for t in cond["ref_audios"]],
            images=[t.to(dev) for t in cond["ref_images"]],
            videos=[t.to(dev) for t in cond["ref_videos"]],
            audio_parents=cond["audio_parents"],
        )
        seq = Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=request.fps,
            stride=ec.vae_stride[0],
            audio_len=A,
            text=cond["text"].to(dev),
            refs=refs,
            device=dev,
        )
        mode_suffix = ""
        if self.sparse_d20 or self.step_cache != "off":
            parts = []
            if self.sparse_d20:
                parts.append("sparse=d20")
            if self.step_cache != "off":
                parts.append(f"cache={self.step_cache}")
            mode_suffix = " [" + ", ".join(parts) + "]"
        print_rank_0(f"[pro6000-1gpu:{engine.dram_mode}{mode_suffix}] {width}x{height} @ {request.fps:g}fps ({seq.valid} tokens)")
        v_noise = sample_noise((1, ec.z_dim, *grid), seed=request.seed, stream="base_video", device=dev)[0]
        a_noise = sample_noise((1, A, 64), seed=request.seed, stream="base_audio", device=dev)[0]
        ff = None if cond["first_frame"] is None else cond["first_frame"].to(dev)
        if self.sparse_d20 or self.step_cache != "off":
            from .sm120_sparse_s8 import pro6000_sparse_s8_context

            with pro6000_sparse_s8_context(
                m,
                engine.model,
                seq,
                sparse_d20=self.sparse_d20,
                cache_mode=self.step_cache,
                video_shift=ec.shift,
                audio_shift=ec.audio_shift,
                steps=ec.num_inference_steps,
            ):
                video, audio = denoise(
                    engine.model,
                    seq,
                    video=v_noise,
                    audio=a_noise,
                    first_frame=ff,
                    steps=ec.num_inference_steps,
                    video_shift=ec.shift,
                    audio_shift=ec.audio_shift,
                )
        else:
            video, audio = denoise(
                engine.model,
                seq,
                video=v_noise,
                audio=a_noise,
                first_frame=ff,
                steps=ec.num_inference_steps,
                video_shift=ec.shift,
                audio_shift=ec.audio_shift,
            )
        del seq
        return video.cpu(), audio.cpu()

    @torch.no_grad()
    def _decode_and_save(
        self,
        video_lat: torch.Tensor,
        audio_lat: torch.Tensor,
        fps: float,
        output_path: Optional[str],
        turbo_vae: Any,
        wan_vae: Any,
        audio_vae: AudioVAE,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.ec.video_decoder == "turbo":
            vid = turbo_vae.decode(video_lat[None].to(self.device, torch.bfloat16))[0]
        else:
            vid = wan_vae.decode(video_lat[None].to(self.device, torch.float32))[0]
        chunks = []
        for start in range(0, vid.shape[1], _DECODE_CHUNK):
            c = vid[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(c.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        tail = tail_frames(fps)
        frames = torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()
        waveform = audio_vae.decode(audio_lat.to(self.device)).T.float().cpu().numpy()
        if output_path is not None:
            save_video(output_path, frames, fps, waveform, audio_vae.sample_rate)
            print_rank_0(f"[magi2] saved {output_path}")
        return frames, waveform

    def run_batch(self, items: list[tuple[Request, str]]) -> None:
        """Execute a batch of `(Request, output_path)` items cleanly in either `in_memory` or `nvme_64g` mode."""
        if not items:
            return
        if self._keep_warm:
            for req, out_p in items:
                self.run(req, out_p)
            return

        # Ensure NVFP4 checkpoint is resolved/downloaded before AudioVAE looks for audio_latent_stats.safetensors
        resolve_nvfp4_checkpoint_dir(self.ec.model_path, self.nvfp4_model_path, auto_download=True)
        audio_stats = resolve_audio_latent_stats_path(self.ec, self.nvfp4_model_path)

        # Sequential 3-phase lifecycle (keeps peak VRAM <= 80 GiB on 96 GiB PRO 6000 in both `in_memory` & `nvme_64g`):
        mode_tag = self.resolved_dram_mode
        print_rank_0(f"[pro6000-1gpu:{mode_tag}] Phase 1/3: Encoding {len(items)} request(s) with isolated Qwen3.5-27B...")
        te = JointTextEncoder(self.ec.txt_model_path, self.device, offload=False)
        need_media_vae = any(req.image is not None or bool(req.reference_groups) for req, _ in items)
        vae = get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32) if need_media_vae else None
        aud_vae = AudioVAE(self.ec.audio_vae_model_path, audio_stats, self.device) if need_media_vae else None
        encoded: list[tuple[Request, str, dict[str, Any], int, int]] = []
        for req, out_p in items:
            cond, w, h = self._encode_one_condition(req, te, vae, aud_vae)
            encoded.append((req, out_p, cond, w, h))
        del te, vae, aud_vae
        gc.collect()
        torch.cuda.empty_cache()

        print_rank_0(f"[pro6000-1gpu:{mode_tag}] Phase 2/3: Denoising {len(encoded)} request(s) (dram_mode={mode_tag})...")
        engine = SingleCardNVFP4Engine(
            self.config,
            self.device,
            dram_mode=mode_tag,
            nvfp4_model_path=self.nvfp4_model_path,
            nvme_cache_dir=self.nvme_cache_dir,
            resident=self.resident,
        )
        denoised: list[tuple[Request, str, torch.Tensor, torch.Tensor]] = []
        try:
            for req, out_p, cond, w, h in encoded:
                v_lat, a_lat = self._denoise_one(engine, req, cond, w, h)
                denoised.append((req, out_p, v_lat, a_lat))
        finally:
            engine.close()
            del engine, encoded
            gc.collect()
            torch.cuda.empty_cache()

        print_rank_0(f"[pro6000-1gpu:{mode_tag}] Phase 3/3: Decoding {len(denoised)} video/audio clip(s) to MP4...")
        turbo_vae = get_turbo_vaed(self.ec.turbo_vae_model_path, self.device, torch.bfloat16) if self.ec.video_decoder == "turbo" else None
        wan_vae = None if self.ec.video_decoder == "turbo" else get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32)
        aud_dec = AudioVAE(self.ec.audio_vae_model_path, audio_stats, self.device)
        for req, out_p, v_lat, a_lat in denoised:
            self._decode_and_save(v_lat, a_lat, req.fps, out_p, turbo_vae, wan_vae, aud_dec)
        del turbo_vae, wan_vae, aud_dec, denoised
        gc.collect()
        torch.cuda.empty_cache()

    def generate(self, request: Request) -> tuple[np.ndarray, np.ndarray]:
        resolve_nvfp4_checkpoint_dir(self.ec.model_path, self.nvfp4_model_path, auto_download=True)
        audio_stats = resolve_audio_latent_stats_path(self.ec, self.nvfp4_model_path)

        te = JointTextEncoder(self.ec.txt_model_path, self.device, offload=False)
        need_media = request.image is not None or bool(request.reference_groups)
        vae = get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32) if need_media else None
        aud_enc = AudioVAE(self.ec.audio_vae_model_path, audio_stats, self.device) if need_media else None
        cond, w, h = self._encode_one_condition(request, te, vae, aud_enc)
        del te, vae, aud_enc
        gc.collect()
        torch.cuda.empty_cache()

        engine = SingleCardNVFP4Engine(
            self.config,
            self.device,
            dram_mode=self.resolved_dram_mode,
            nvfp4_model_path=self.nvfp4_model_path,
            nvme_cache_dir=self.nvme_cache_dir,
            resident=self.resident,
        )
        try:
            v_lat, a_lat = self._denoise_one(engine, request, cond, w, h)
        finally:
            engine.close()
            del engine, cond
            gc.collect()
            torch.cuda.empty_cache()

        turbo_vae = get_turbo_vaed(self.ec.turbo_vae_model_path, self.device, torch.bfloat16) if self.ec.video_decoder == "turbo" else None
        wan_vae = None if self.ec.video_decoder == "turbo" else get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32)
        aud_dec = AudioVAE(self.ec.audio_vae_model_path, audio_stats, self.device)
        out = self._decode_and_save(v_lat, a_lat, request.fps, None, turbo_vae, wan_vae, aud_dec)
        del turbo_vae, wan_vae, aud_dec
        gc.collect()
        torch.cuda.empty_cache()
        return out

    def run(self, request: Request, output_path: str) -> None:
        if not self._keep_warm:
            self.run_batch([(request, output_path)])
            return
        frames, waveform = self.generate(request)
        assert self._audio_vae is not None
        save_video(output_path, frames, request.fps, waveform, self._audio_vae.sample_rate)
        print_rank_0(f"[magi2] saved {output_path}")
