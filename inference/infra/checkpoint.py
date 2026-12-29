# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Building a MAGI-2 model from a released checkpoint.

A checkpoint is a directory of ``*.safetensors`` shards holding every tensor whole, under the model's parameter names,
and the ``model.safetensors.index.json`` mapping each name to its shard. The MoE expert tensors hold every head,
head-major ([num_heads * num_experts, ...]); each rank reads only its heads' rows
(:class:`inference.model.magi2.MultiHeadMoE`), and the heads padded for expert parallelism are zeros.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Optional

import torch
from safetensors import safe_open

from inference.common.magi2_config import ModelConfig
from inference.model.magi2 import Magi2Transformer, MultiHeadMoE
from inference.utils import print_rank_0

INDEX_FILE = "model.safetensors.index.json"
_EXPERT_WEIGHTS = ("W_gate_up", "W_down")
_ROUTER_ROWS = ("router.weight", "router.expert_bias")


def _checkpoint_index(ckpt_dir: str) -> dict[str, str]:
    path = os.path.join(ckpt_dir, INDEX_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {INDEX_FILE} under {ckpt_dir}")
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    return {name: os.path.join(ckpt_dir, shard) for name, shard in weight_map.items()}


def _moe_owner(model: Magi2Transformer, name: str) -> tuple[MultiHeadMoE, str] | None:
    """The MoE a parameter name belongs to and its name inside it, if any."""
    prefix, sep, local = name.partition(".moe_mlp.")
    if not sep:
        return None
    return model.get_submodule(prefix + ".moe_mlp"), local


def _read(f, model: Magi2Transformer, name: str, target: torch.Tensor) -> torch.Tensor:
    owner = _moe_owner(model, name)
    if owner is None or not (owner[1] in _EXPERT_WEIGHTS or owner[1] in _ROUTER_ROWS):
        return f.get_tensor(name)
    moe, local = owner
    E = moe.num_experts
    if local in _ROUTER_ROWS:
        first, last = 0, moe.num_heads
    else:
        first, last = moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads)
    rows = f.get_slice(name)[first * E : max(first, last) * E]
    if rows.shape[0] < target.shape[0]:
        rows = torch.cat([rows, rows.new_zeros(target.shape[0] - rows.shape[0], *rows.shape[1:])])
    return rows


@torch.no_grad()
def _load_module_(model: Magi2Transformer, submod, prefix: str, index: dict[str, str], device: torch.device) -> int:
    """Fill ``submod`` from the checkpoint tensors under ``prefix``."""
    submod.to_empty(device=device)
    targets = submod.state_dict()
    names = [f"{prefix}.{name}" for name in targets]
    missing = sorted(set(names) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from checkpoint, e.g. {missing[:5]}")
    by_file = defaultdict(list)
    for name in names:
        by_file[index[name]].append(name)
    for path, shard_names in sorted(by_file.items()):
        with safe_open(path, framework="pt") as f:
            for full_name in shard_names:
                local_name = full_name[len(prefix) + 1 :]
                target = targets[local_name]
                tensor = _read(f, model, full_name, target)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"{full_name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, "
                        f"model {tuple(target.shape)} {target.dtype}"
                    )
                target.copy_(tensor)
    return len(names)


def _want_fp8(device: torch.device, fp8: Optional[bool]) -> bool:
    if fp8 is not None:
        return fp8
    raw = os.environ.get("MAGI2_FP8", "auto").strip().lower()
    if raw in ("", "auto"):
        return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9
    if raw in ("1", "true", "on", "yes", "fp8"):
        return True
    if raw in ("0", "false", "off", "no", "bf16"):
        return False
    raise ValueError(f"MAGI2_FP8 must be auto, 1 or 0, got {raw!r}")


@torch.no_grad()
def _load_fp8_model(config: ModelConfig, ckpt_dir: str, device: torch.device) -> Magi2Transformer:
    """Build on meta and stage one layer at a time: load its BF16 weights, quantize in place, keep it resident."""
    if os.environ.get("MAGI2_FP8_MODE", "high_fidelity").strip().lower() in ("turbo", "f2", "a2a"):
        from inference.model.fp8_sm90_turbo import quantize_layer_fp8_
    else:
        from inference.model.fp8_sm90 import quantize_layer_fp8_

    with torch.device("meta"):
        model = Magi2Transformer(config)
    index = _checkpoint_index(ckpt_dir)
    all_targets = model.state_dict()
    missing = sorted(set(all_targets) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from {ckpt_dir}, e.g. {missing[:5]}")

    loaded = _load_module_(model, model.pre_adapter, "pre_adapter", index, device)
    model.reset_buffers()
    loaded += _load_module_(model, model.post_adapter, "post_adapter", index, device)
    for layer_idx, layer in enumerate(model.block.layers):
        loaded += _load_module_(model, layer, f"block.layers.{layer_idx}", index, device)
        quantize_layer_fp8_(layer)
    unused = len(set(index) - set(all_targets))
    print_rank_0(f"[magi2] loaded and quantized {loaded} tensors from {ckpt_dir} ({unused} unused)")
    return model.eval()


@torch.no_grad()
def load_model(
    config: ModelConfig, ckpt_dir: str, device: torch.device, *, fp8: Optional[bool] = None
) -> Magi2Transformer:
    """Build the model on ``device`` and fill it from ``ckpt_dir``; every parameter and buffer must be found.

    On Hopper (SM90) and newer the transformer is quantized to native W8A8 FP8 while each layer is loaded, so all
    layers remain resident on the GPU. Set ``MAGI2_FP8=0`` (or ``fp8=False``) for the BF16 path.
    """
    if _want_fp8(device, fp8):
        return _load_fp8_model(config, ckpt_dir, device)

    with torch.device("meta"):
        model = Magi2Transformer(config)
    model.to_empty(device=device)
    model.reset_buffers()

    index = _checkpoint_index(ckpt_dir)
    targets = model.state_dict()
    missing = sorted(set(targets) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from {ckpt_dir}, e.g. {missing[:5]}")
    by_file = defaultdict(list)
    for name in targets:
        by_file[index[name]].append(name)
    for path, names in sorted(by_file.items()):
        with safe_open(path, framework="pt") as f:
            for name in names:
                target = targets[name]
                tensor = _read(f, model, name, target)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"{name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, model {tuple(target.shape)} {target.dtype}"
                    )
                target.copy_(tensor)
    unused = len(set(index) - set(targets))
    print_rank_0(f"[magi2] loaded {len(targets)} tensors from {ckpt_dir} ({unused} unused)")
    return model.eval()
