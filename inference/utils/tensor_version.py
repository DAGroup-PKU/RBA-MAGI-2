"""Version-counter helper that is safe for inference-mode tensors.

ComfyUI executes custom nodes inside ``torch.inference_mode()``. Tensors created there do not track
a version counter, so reading ``tensor._version`` raises ``RuntimeError: Inference tensors do not
track version counter.``. Upstream SM120 cache keys use ``_version`` to detect weight mutations;
here inference tensors report a stable sentinel (-1) instead, while normal tensors keep the real
version counter.
"""

from __future__ import annotations

import torch

# Version value returned for inference tensors (or tensors without a usable version counter).
INFERENCE_VERSION = -1


def tensor_version(tensor) -> int:
    """Return ``tensor._version`` or ``INFERENCE_VERSION`` for inference-mode tensors."""
    if tensor is None:
        return 0
    try:
        if torch.is_inference(tensor):
            return INFERENCE_VERSION
    except Exception:
        pass
    try:
        return int(tensor._version)
    except (RuntimeError, AttributeError, TypeError):
        return INFERENCE_VERSION
