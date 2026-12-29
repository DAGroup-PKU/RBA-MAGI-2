"""Unified Kernel & Runtime Backend Selector for RBA-fast-magi-2 (`--kernel-backend {auto,b300,pro6000,hopper,upstream}`).

Hardware & Mode Matrix:
  - `b300`    (`SM100/SM103`, NVIDIA Blackwell B200 / B300):
      Activates `rba_magi2.install(preset)` (`stack9` default) + optional `magi_cache` step reuse + `magi_sparse`.
  - `pro6000` (`SM120`, NVIDIA RTX PRO 6000 Blackwell 96 GiB):
      * 8-GPU (`world_size == 8`): Native SM120 NVFP4 (`DAGroup-PKU/RBA-MAGI-2-NVFP4`) / FP8 Tensor Core kernels +
        fused `Attention`/20-step `Sinkhorn` + zero-sync `MultiHeadMoE` + dual-stream communication overlap.
      * 1-GPU (`world_size == 1` or `--single-gpu`): `SingleCardPro6000Pipeline` with two explicit DRAM modes:
          - `--dram-mode in_memory`: zero-NVMe full in-memory Pinned DRAM mode;
          - `--dram-mode nvme_64g` : 64 GiB Host DRAM + direct NVMe `safetensors` streaming mode.
  - `hopper`  (`SM90`, NVIDIA H100 / H200):
      Uses the repository's native SM90 BF16 / FP8 / NVFP4 Hopper pipeline.
  - `upstream`:
      Unmodified reference PyTorch execution.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Optional

import torch

from inference.common.magi2_config import Magi2Config
from inference.infra import parallel
from inference.pipeline.pipeline import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    Magi2Pipeline,
    Request,
    denoise,
    latent_lengths,
    sample_noise,
    save_video,
    tail_frames,
)
from inference.pipeline.data_proxy import References, Sequence
from inference.utils import print_mem_info_rank_0, print_rank_0


KERNEL_BACKENDS = ("auto", "b300", "pro6000", "hopper", "upstream")
DRAM_MODES = ("auto", "in_memory", "nvme_64g")
QUANT_MODES = ("auto", "nvfp4", "fp8", "bf16")
SPARSE_MODES = ("off", "auto", "30", "20", "12", "8")


@dataclass
class BackendOptions:
    kernel_backend: str = "auto"
    dram_mode: str = "auto"
    quant_mode: str = "auto"
    sparse_mode: str = "off"
    b300_preset: str = "stack9"
    b300_step_cache: str = "dense"
    nvfp4_model_path: Optional[str] = None
    nvme_cache_dir: Optional[str] = None
    resident_moe_layers: Optional[int] = None
    single_gpu: bool = False


def resolve_kernel_backend(requested: str = "auto", device: Optional[torch.device] = None) -> str:
    req = (requested or os.environ.get("MAGI2_KERNEL_BACKEND") or os.environ.get("MAGI2_BACKEND") or "auto").strip().lower()
    if req in ("pro6000_ram", "pro6000_nvme", "sm120"):
        return "pro6000"
    if req in ("sm100", "sm103", "b200"):
        return "b300"
    if req in ("sm90",):
        return "hopper"
    if req != "auto":
        if req not in KERNEL_BACKENDS:
            raise ValueError(f"Unknown --kernel-backend {requested!r}; choose from {KERNEL_BACKENDS}")
        return req

    if not torch.cuda.is_available():
        return "upstream"
    major, _ = torch.cuda.get_device_capability(device)
    if major == 12:
        return "pro6000"
    if major == 10:
        return "b300"
    if major == 9:
        return "hopper"
    return "upstream"


class B300AcceleratedPipeline(Magi2Pipeline):
    """8x B300 (`SM100/SM103`) pipeline wrapping `rba_magi2.install(preset)` + `magi_cache` + `magi_sparse`."""

    def __init__(self, config: Magi2Config, device: torch.device, opts: BackendOptions) -> None:
        super().__init__(config, device)
        import rba_magi2
        rba_magi2.install(opts.b300_preset)
        self._b300_opts = opts
        print_rank_0(
            f"[b300] Installed rba_magi2 preset={opts.b300_preset!r} "
            f"(step_cache={opts.b300_step_cache!r}, sparse={opts.sparse_mode!r})"
        )

    @torch.no_grad()
    def generate(self, request: Request):
        if self._b300_opts.b300_step_cache == "dense" and self._b300_opts.sparse_mode in ("off", "", "0"):
            return super().generate(request)

        if request.resolution not in SIZES:
            raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")

        dev, ec = self.device, self.ec
        width, height = SIZES[request.resolution][request.aspect_ratio]
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        is_collective_io = hasattr(self, "_decode_video_turbo")
        if getattr(self, "peer_weights", None) is not None:
            self.peer_weights.restore()
        if is_collective_io:
            cond = self._encode_conditions(request, width, height)
            cond = parallel.broadcast_object(cond if parallel.is_main() else None)
        else:
            cond = self._encode_conditions(request, width, height) if parallel.is_main() else None
            cond = parallel.broadcast_object(cond)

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

        import magi_cache
        import magi_sparse

        sparse_spec = None
        if self._b300_opts.sparse_mode not in ("off", "", "0"):
            budget_map = {"auto": 384, "30": 384, "20": 288, "12": 224, "8": 208}
            b_blocks = budget_map.get(self._b300_opts.sparse_mode, 384)
            sparse_spec = (2, b_blocks, 1.0, 2)

        with magi_cache.forward_for(self.model, seq, ec.num_inference_steps, schedule=self._b300_opts.b300_step_cache) as fwd:
            with magi_sparse.activate(self.model, seq, spec=sparse_spec):
                video, audio = denoise(
                    fwd,
                    seq,
                    video=sample_noise((1, ec.z_dim, *grid), seed=request.seed, stream="base_video", device=dev)[0],
                    audio=sample_noise((1, A, 64), seed=request.seed, stream="base_audio", device=dev)[0],
                    first_frame=None if cond["first_frame"] is None else cond["first_frame"].to(dev),
                    steps=ec.num_inference_steps,
                    video_shift=ec.shift,
                    audio_shift=ec.audio_shift,
                )
        del seq
        print_mem_info_rank_0("[magi2] denoising done")
        if is_collective_io:
            frames = self._decode_video(video, tail_frames(request.fps))
            waveform = self._decode_audio(audio) if parallel.is_main() else None
            parallel.barrier()
            return (frames, waveform) if parallel.is_main() else None
        if not parallel.is_main():
            return None
        return self._decode_video(video, tail_frames(request.fps)), self._decode_audio(audio)


class Pro6000MultiGPUPipeline(Magi2Pipeline):
    """8x RTX PRO 6000 (`SM120`, 96 GiB) zero-offload NVFP4 / FP8 distributed pipeline."""

    def __init__(self, config: Magi2Config, device: torch.device, opts: BackendOptions) -> None:
        from inference.infra.peer_weights import PeerWeights
        from inference.model.ear_vae import AudioVAE
        from inference.model.text_encoder import JointTextEncoder
        from inference.model.turbo_vaed import get_turbo_vaed
        from inference.model.vae2_2 import get_vae2_2
        from .pro6000 import load_pro6000_8gpu_model

        ec = config.evaluation_config
        self.config, self.ec, self.device = config, ec, device
        print_rank_0(f"[pro6000-8gpu] Loading 40L 482B transformer (quant={opts.quant_mode!r})")
        self.model = load_pro6000_8gpu_model(
            config.arch_config,
            ec.model_path,
            device,
            quant_mode=opts.quant_mode,
            nvfp4_model_path=opts.nvfp4_model_path,
        )

        if hasattr(Magi2Pipeline, "_decode_video_turbo"):
            self.vae = None
            self.text_encoder = JointTextEncoder(ec.txt_model_path, device, offload=ec.offload_text_encoder)
            self.turbo_vae = (
                get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)
                if ec.video_decoder == "turbo"
                else None
            )
            if parallel.is_main():
                self.audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, device)
            self.peer_weights = None
        else:
            if parallel.is_main():
                self.text_encoder = JointTextEncoder(ec.txt_model_path, device, offload=ec.offload_text_encoder)
                self.vae = get_vae2_2(ec.vae_model_path, device, weight_dtype=torch.float32)
                if ec.video_decoder == "turbo":
                    self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)
                self.audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, device)
            self.peer_weights = None
            if ec.offload_text_encoder and parallel.world_size() > 1 and device.type == "cuda":
                self.peer_weights = PeerWeights(self.text_encoder.model if parallel.is_main() else None, device)
        parallel.barrier()
        print_mem_info_rank_0("[pro6000-8gpu] models loaded")


def build_pipeline(config: Magi2Config, device: torch.device, opts: BackendOptions):
    """Instantiate the appropriate MAGI-2 pipeline for `--kernel-backend` and `--dram-mode`."""
    backend = resolve_kernel_backend(opts.kernel_backend, device)
    ws = parallel.world_size()
    print_rank_0(
        f"[rba-fast-magi-2] Selected kernel_backend={backend!r} "
        f"(world_size={ws}, dram_mode={opts.dram_mode!r}, quant={opts.quant_mode!r}, sparse={opts.sparse_mode!r})"
    )

    if backend == "pro6000":
        from .pro6000 import SingleCardPro6000Pipeline
        if ws == 1 or opts.single_gpu:
            return SingleCardPro6000Pipeline(
                config,
                device,
                dram_mode=opts.dram_mode,
                nvfp4_model_path=opts.nvfp4_model_path,
                nvme_cache_dir=opts.nvme_cache_dir,
                resident=opts.resident_moe_layers,
            )
        return Pro6000MultiGPUPipeline(config, device, opts)

    if backend == "b300":
        return B300AcceleratedPipeline(config, device, opts)

    if backend == "upstream":
        os.environ["MAGI2_FAST_BF16"] = "0"
    return Magi2Pipeline(config, device)
