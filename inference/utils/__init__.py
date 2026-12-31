# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

from .logger import print_mem_info_rank_0, print_rank_0

__all__ = ["print_mem_info_rank_0", "print_rank_0"]


def save_video(frames, waveform, path, *, fps, sample_rate=44100):
    """ComfyUI runner compatibility wrapper for pipeline.save_video."""
    from ..pipeline.pipeline import save_video as _pipeline_save_video

    return _pipeline_save_video(path, frames, fps, waveform, sample_rate)
