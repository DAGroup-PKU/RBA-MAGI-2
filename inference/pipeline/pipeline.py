# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""MAGI-2 end to end: prompt (+ first frame, + references) -> video and audio latents -> mp4.

Every rank holds its share of the transformer and runs every denoising step. Rank 0 alone holds the text encoder and
the VAEs: it encodes the request, broadcasts the conditions, and decodes and saves the result.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from PIL import Image

from inference.common.magi2_config import Magi2Config
from inference.infra import parallel
from inference.infra.checkpoint import load_model
from inference.model.ear_vae import AudioVAE
from inference.model.magi2 import Magi2Transformer
from inference.model.text_encoder import JointTextEncoder
from inference.model.turbo_vaed import get_turbo_vaed
from inference.model.vae2_2 import get_vae2_2
from inference.prompt_enhancement import enhance_prompt
from inference.utils import print_mem_info_rank_0, print_rank_0

from .data_proxy import References, Sequence
from .references import (
    FFMPEG,
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)

# Generated (width, height) per resolution and aspect ratio.
SIZES = {
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}
ASPECT_RATIOS = tuple(SIZES["720p"])
FRAME_RATES = (25.0, 12.5)
# Frames of the uint8 conversion per GPU chunk after the decode.
_DECODE_CHUNK = 16


@dataclass
class Request:
    prompt: str
    # First frame (image-to-video); None for text-to-video.
    image: Optional[str] = None
    # Reference media, in slot order: [{"image_path"|"video_path"|"audio_path": path}, ...] (or the JSON of it).
    reference_groups: list = field(default_factory=list)
    seconds: float = 10.0
    resolution: str = "720p"
    aspect_ratio: str = "16:9"
    fps: float = 25.0
    seed: int = 42
    enhance_prompt: bool = True


# ---------------------------------------------------------------------------
# Geometry and media
# ---------------------------------------------------------------------------


def _snap(frames: float) -> float:
    """A frame count within 1e-6 of an integer counts as that integer."""
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    """Copies of the last decoded frame that end a clip: one at 25 fps, none at 12.5 fps."""
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float, stride: int) -> tuple[int, int]:
    """(video, audio) latent frames of a ``seconds`` request at ``fps``. The video VAE decodes 1 + stride * k frames,
    and the ``tail_frames`` after them make the clip at least ``seconds`` long (10 s at 25 fps: 63 latents, 249
    decoded frames, 250 saved; at 12.5 fps: 32 latents, 125 frames); the audio (44.1 kHz / 1024) covers the clip."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("the duration must be positive and finite")
    tail = tail_frames(fps)
    video = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100 / 1024))


def resizecrop(image: Image.Image, th: int, tw: int) -> Image.Image:
    """Center-crop ``image`` to the th:tw aspect ratio."""
    w, h = image.size
    if w == tw and h == th:
        return image
    if h / w > th / tw:
        new_w, new_h = int(w), int(int(w) * th / tw)
    else:
        new_w, new_h = int(int(h) * tw / th), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def _vae_input(frames: np.ndarray, device) -> torch.Tensor:
    """[T, H, W, 3] uint8 -> [1, 3, T, H, W] fp32 in [-1, 1]."""
    value = torch.as_tensor(frames).to(device).permute(3, 0, 1, 2).unsqueeze(0)
    return value.to(torch.float32).div_(127.5).sub_(1)


def save_video(path: str, frames: np.ndarray, fps: float, audio=None, sample_rate=44100):
    """Write [T, H, W, 3] uint8 ``frames`` as H.264 at ``fps``, with the [S, 2] ``audio`` as AAC."""
    T, H, W, _ = frames.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [FFMPEG, "-y", "-loglevel", "error"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:"]
        if audio is not None:
            wav = os.path.join(tmp, "audio.wav")
            sf.write(wav, audio, sample_rate)
            cmd += ["-i", wav]
        cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-bf", "0"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-shortest"]
        # Written aside and moved in whole, so an interrupted run leaves no partial mp4 at ``path``.
        staged = os.path.join(tmp, "video.mp4")
        subprocess.run(cmd + [staged], input=np.ascontiguousarray(frames).tobytes(), check=True)
        shutil.move(staged, path)


# ---------------------------------------------------------------------------
# Denoising: Euler on a shifted schedule, no classifier-free guidance
# ---------------------------------------------------------------------------


def sample_noise(shape, *, seed: int, stream: str, device) -> torch.Tensor:
    """fp32 standard normal noise of one stream ("base_video", "base_audio") of a request seed, drawn on the host from
    the stream's own generator: the same on every GPU."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator).to(device)


def _shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * t / (1 + (shift - 1) * t)


_STEP_CACHE_SKIP_W8S5 = frozenset({8, 10, 11, 13, 14})


def _step_cache_mode() -> str:
    raw = os.environ.get("MAGI2_STEP_CACHE", "0").strip().lower()
    if raw in ("", "0", "off", "false", "none"):
        return "0"
    if raw == "w8s5":
        return "w8s5"
    raise ValueError(f"MAGI2_STEP_CACHE must be 0 or w8s5, got {raw!r}")


@torch.no_grad()
def denoise(
    model: Magi2Transformer,
    seq: Sequence,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: Optional[torch.Tensor],
    steps: int,
    video_shift: float,
    audio_shift: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler from noise video [C, T, H, W] / audio [A, 64] on the shifted schedules, every step
    x <- x - v(x, t) (t - t_next). ``first_frame`` [C, 1, H, W] (image-to-video) is held clean at time 0."""
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video_ts, audio_ts = _shift(schedule, video_shift), _shift(schedule, audio_shift)
    T = video.shape[1]

    def hold(x: torch.Tensor) -> torch.Tensor:
        return x if first_frame is None else torch.cat([first_frame.to(x), x[:, 1:]], dim=1)

    cache_mode = _step_cache_mode()
    if cache_mode == "w8s5" and steps != 16:
        raise ValueError(f"MAGI2_STEP_CACHE=w8s5 requires 16 Euler steps, got {steps}")
    skipped = _STEP_CACHE_SKIP_W8S5 if cache_mode == "w8s5" else frozenset()
    cached_velocity: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    for i in range(steps):
        video = hold(video)
        video_t = video_ts[i].repeat(T)
        if first_frame is not None:
            video_t[0] = 0
        if i in skipped:
            if cached_velocity is None:
                raise RuntimeError(f"MAGI2_STEP_CACHE=w8s5 has no cached velocity for step {i}")
            v_video, v_audio = cached_velocity
        else:
            v_video, v_audio = seq.forward(model, video, video_t, audio, audio_t=float(audio_ts[i]))
            if cache_mode == "w8s5":
                cached_velocity = (v_video, v_audio)
        video = hold(video - v_video * (video_ts[i] - video_ts[i + 1]).to(video.device))
        audio = audio - v_audio * (audio_ts[i] - audio_ts[i + 1]).to(audio.device)
        suffix = " (cached)" if i in skipped else ""
        print_rank_0(f"[magi2] step {i + 1}/{steps}{suffix}")
    return video, audio


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


class Magi2Pipeline:
    def __init__(self, config: Magi2Config, device: torch.device) -> None:
        ec = config.evaluation_config
        self.config, self.ec, self.device = config, ec, device
        self.vae = None

        print_rank_0("[magi2] loading the transformer")
        self.model = load_model(config.arch_config, ec.model_path, device)

        self.text_encoder = JointTextEncoder(ec.txt_model_path, device, offload=ec.offload_text_encoder)
        self.turbo_vae = (
            get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)
            if ec.video_decoder == "turbo"
            else None
        )
        if parallel.is_main():
            self.audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, device)
        parallel.barrier()
        print_mem_info_rank_0("[magi2] models loaded")

    def _get_vae(self):
        if not parallel.is_main():
            raise RuntimeError("the Wan VAE is only loaded on rank 0")
        if self.vae is None:
            self.vae = get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32)
        return self.vae

    # Rank 0: encoders

    @torch.no_grad()
    def _encode_image(self, path: str, width: int, height: int) -> torch.Tensor:
        """First frame -> [C, 1, h, w] latent: center-cropped to the aspect ratio, then lanczos-resized."""
        image = resizecrop(load_image(path), height, width).resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
        pixels = (2.0 * pixels - 1.0).to(self.device, torch.bfloat16)
        return self._get_vae().encode(pixels[None, :, None].float())[0]

    @torch.no_grad()
    def _encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        return self._get_vae().encode(_vae_input(frames, self.device))[0]

    @torch.no_grad()
    def _encode_conditions(self, request: Request, width: int, height: int) -> dict:
        """Everything the denoising needs from the request, on the host. Rank 0 enhances and preprocesses the
        request; every rank runs the tensor-parallel text encoder."""
        if parallel.is_main():
            groups = parse_groups(request.reference_groups)
            prompt = request.prompt
            if request.enhance_prompt and not groups:
                prompt = enhance_prompt(prompt, request.image)
                print_rank_0(f"[magi2] prompt enhanced ({len(prompt)} chars)")
            request_cond = {"prompt": prompt, "groups": groups}
        else:
            request_cond = None
        request_cond = parallel.broadcast_object(request_cond)
        prompt, groups = request_cond["prompt"], request_cond["groups"]
        text = self.text_encoder.encode(prompt, groups)
        print_rank_0(f"[magi2] text features {tuple(text.shape)}")
        if not parallel.is_main():
            return {"text": text}

        images, videos, audios, parents = split_groups(groups)
        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        return {
            "text": text,
            "audio_parents": parents,
            "first_frame": None if request.image is None else self._encode_image(request.image, width, height).cpu(),
            "ref_audios": [
                self.audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                for path, own in zip(audios, own_track)
            ],
            "ref_images": [self._encode_frames(prepare_reference_image(p)).cpu() for p in images],
            "ref_videos": [self._encode_frames(prepare_reference_video(p)).cpu() for p in videos],
        }

    # Decoders

    @staticmethod
    def _video_to_uint8_gpu(video: torch.Tensor) -> torch.Tensor:
        """[3, T, H, W] -> [T, H, W, 3] uint8 on the device."""
        chunks = []
        for start in range(0, video.shape[1], _DECODE_CHUNK):
            chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8))
        return torch.cat(chunks)

    @staticmethod
    def _video_to_uint8(video: torch.Tensor) -> torch.Tensor:
        """[3, T, H, W] -> [T, H, W, 3] uint8 on the host."""
        return Magi2Pipeline._video_to_uint8_gpu(video).cpu()

    @torch.no_grad()
    def _decode_video_turbo(self, latent: torch.Tensor, tail: int) -> Optional[np.ndarray]:
        """Window-parallel Turbo-VAED decode; every rank decodes its share and rank 0 returns the clip."""
        z = latent[None].to(self.device, torch.bfloat16)
        z, num_padding_frames, windows = self.turbo_vae.prepare_windows(z)
        ws, rank = parallel.world_size(), parallel.rank()
        local = []
        for index, window in enumerate(windows):
            if index % ws == rank:
                decoded = self.turbo_vae.decode_window(z, window)[0]
                local.append((index, self._video_to_uint8_gpu(decoded)))
                del decoded
        local_meta = [(index, int(frames.shape[0])) for index, frames in local]
        if ws > 1:
            gathered = [None] * ws
            dist.all_gather_object(gathered, local_meta)
        else:
            gathered = [local_meta]
        max_frames = max(sum(count for _, count in items) for items in gathered)
        height = z.shape[-2] * self.turbo_vae.spatial_compression_ratio
        width = z.shape[-1] * self.turbo_vae.spatial_compression_ratio
        send = torch.zeros((max_frames, height, width, 3), dtype=torch.uint8, device=self.device)
        offset = 0
        for _, frames in local:
            send[offset : offset + frames.shape[0]].copy_(frames)
            offset += frames.shape[0]
        del local
        if ws == 1:
            recv = [send]
        else:
            recv = [torch.empty_like(send) for _ in range(ws)] if rank == 0 else None
            dist.gather(send, recv, dst=0)
        if rank != 0:
            return None
        total = sum(count for rank_items in gathered for _, count in rank_items)
        locations = {}
        for src, rank_items in enumerate(gathered):
            offset = 0
            for index, count in rank_items:
                locations[index] = (src, offset, count)
                offset += count
        frames = torch.empty((total, height, width, 3), dtype=torch.uint8, device=self.device)
        offset = 0
        for index in range(len(windows)):
            src, src_offset, count = locations[index]
            frames[offset : offset + count].copy_(recv[src][src_offset : src_offset + count])
            offset += count
        if num_padding_frames:
            frames = frames[: -num_padding_frames * self.turbo_vae.temporal_compression_ratio]
        if tail:
            frames = torch.cat([frames, frames[-1:].repeat(tail, 1, 1, 1)], dim=0)
        return frames.cpu().numpy()

    @torch.no_grad()
    def _decode_video(self, latent: torch.Tensor, tail: int) -> Optional[np.ndarray]:
        """[C, T, H, W] latent -> [T' + tail, H', W', 3] uint8, ending in ``tail`` copies of the last frame."""
        if self.ec.video_decoder == "turbo":
            return self._decode_video_turbo(latent, tail)
        if not parallel.is_main():
            return None
        video = self._get_vae().decode(latent[None].to(self.device, torch.float32))[0]
        frames = self._video_to_uint8(video)
        if tail:
            frames = torch.cat([frames, frames[-1:].repeat(tail, 1, 1, 1)], dim=0)
        return frames.numpy()

    @torch.no_grad()
    def _decode_audio(self, latent: torch.Tensor) -> np.ndarray:
        """[A, 64] latent -> [S, 2] float32 waveform at 44.1 kHz."""
        return self.audio_vae.decode(latent).T.float().cpu().numpy()

    # Generation

    @torch.no_grad()
    def generate(self, request: Request) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Run one request on every rank. Rank 0 returns (frames [T, H, W, 3] uint8 at ``request.fps``, audio
        [S, 2]); the other ranks return None."""
        if request.resolution not in SIZES:
            raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")
        dev, ec = self.device, self.ec
        width, height = SIZES[request.resolution][request.aspect_ratio]
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        print_rank_0(
            f"[magi2] {width}x{height} at {request.fps:g} fps, {T} video / {A} audio latents, seed {request.seed}"
        )

        cond = self._encode_conditions(request, width, height)
        cond = parallel.broadcast_object(cond if parallel.is_main() else None)

        def to(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t.to(dev) for t in tensors]

        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        refs = References(
            audios=to(cond["ref_audios"]),
            images=to(cond["ref_images"]),
            videos=to(cond["ref_videos"]),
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
        print_rank_0(f"[magi2] {seq.valid} tokens")
        video, audio = denoise(
            self.model,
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

        frames = self._decode_video(video, tail_frames(request.fps))
        waveform = self._decode_audio(audio) if parallel.is_main() else None
        parallel.barrier()
        return (frames, waveform) if parallel.is_main() else None

    def run(self, request: Request, output_path: str) -> None:
        result = self.generate(request)
        if result is not None:
            frames, waveform = result
            save_video(output_path, frames, request.fps, waveform, self.audio_vae.sample_rate)
            print_rank_0(f"[magi2] saved {output_path}")
        parallel.barrier()
