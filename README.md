# RBA-fast-magi-2

<p align="center">
  <a href="https://github.com/AI4AI-for-Anything/ResearchBoost-Agent"><img alt="Powered by ResearchBoost-Agent (RBA)" src="https://img.shields.io/badge/Powered%20by-ResearchBoost--Agent%20(RBA)-2563eb"></a>
  <a href="https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4"><img alt="Hugging Face RBA-MAGI-2-NVFP4" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-RBA--MAGI--2--NVFP4-ff6f00"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MAGI%20Community-0ea5e9"></a>
</p>

Accelerated multi-architecture inference engine for the 482B audio-video diffusion transformer **MAGI-2** (upstream: [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2), commit `bb7cae9`), built by **[ResearchBoost-Agent (RBA)](https://github.com/AI4AI-for-Anything/ResearchBoost-Agent)**.

## Backends

Select the hardware backend via `--kernel-backend {auto,b300,pro6000,hopper,upstream}` (`auto` detects by CUDA compute capability):

| Backend | Hardware | Key Accelerations | Memory Footprint |
| --- | --- | --- | --- |
| **`b300`** | 8× NVIDIA B300 (SM103) / B200 (SM100) | B300 uses BF16 stack9 + S8 + SparseEngine Protect for 16-step T2V. B200 retains the legacy auto policy. | 8× B300 BF16 |
| **`pro6000`** *(8-GPU)* | 8× RTX PRO 6000 96 GB (`SM120`) | Native `sm_120a` **NVFP4** / **FP8** Tensor Core kernels, 99 KB-SMEM fused `Attention` + 20-step `Sinkhorn` (`mHC`) + zero-sync grouped `MultiHeadMoE` + async PCIe overlap | `~72 GiB/GPU` (zero offload, 40L 482B) |
| **`pro6000`** *(1-GPU, `in_memory`)* | 1× RTX PRO 6000 96 GB (`SM120`) | Single-card 482B NVFP4 inference with **zero NVMe I/O** during denoising (all offloaded MoE shards pinned in Host DRAM + async PCIe H2D double-buffering) | `~80 GiB` VRAM, `>= 260 GB` Host RAM |
| **`pro6000`** *(1-GPU, `nvme_64g`)* | 1× RTX PRO 6000 96 GB (`SM120`) | Single-card 482B NVFP4 inference for **64 GB DRAM** hosts: direct NVMe `safetensors` byte-slice streaming into a 3-slot (`5.06 GiB`) pinned ring + isolated 3-phase Encode / Denoise / Decode | `~80 GiB` VRAM, `<= 28 GB` Host RSS |
| **`hopper`** | 8× H100 / H200 (`SM90`) | Fused FlashAttention with sinks, zero-sync SM90 grouped-GEMM MoE, register-resident Sinkhorn, peer NVLink Qwen restore (`main` / `fp8` / `nvfp4` branches) | 8× H200 / H100 |

## Setup & Checkpoints

```bash
pip install -r requirements.txt
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=0
```

Download the pre-quantized 482B NVFP4 weights ([`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4), `277.81 GiB`, 37 shards + `configs.json`) for PRO 6000, or the upstream BF16 weights (`sand-ai/MAGI-2`) for B300/Hopper, alongside the text encoder and VAEs into `ckpt/` (or set `MAGI2_CKPT_ROOT`):

```bash
# PRO 6000 pre-quantized 482B NVFP4 weights (recommended for 8x or 1x RTX PRO 6000)
hf download DAGroup-PKU/RBA-MAGI-2-NVFP4 --local-dir ckpt/RBA-MAGI-2-NVFP4

# Or upstream BF16 weights (for 8x B300 / H200)
hf download sand-ai/MAGI-2 --local-dir ckpt/base

# Shared auxiliary checkpoints (text encoder + video/audio VAEs)
hf download sand-ai/MAGI-2-TurboVAED --local-dir ckpt/turbo_vae
hf download Qwen/Qwen3.5-27B --local-dir ckpt/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ckpt/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir ckpt/ear_vae
```

## Quick Start

### 1. NVIDIA B300 (8-GPU, S8 Cache + SparseEngine Protect)

```bash
# Default B300 fast mode: stack9 + S8 Cache-DiT + SparseEngine Protect
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend b300 --b300-step-cache s8 --sparse protect \
    --prompt "a red fox running across fresh snow at sunrise" \
    --seconds 10 --resolution 720p --fps 25 --output output/

# Disable cache/sparse for exact dense stack9 (or I2V/R2V):
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend b300 --b300-step-cache dense --sparse off \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/
```

Use `requirements-b300.txt` in addition to the base dependencies. The reference environment used PyTorch 2.11 with CUDA 13.0 and FlashAttention 2.8.3.post1 alongside FA4. Run one request at a time per worker group.

On eight local SM103 GPUs, `--sparse auto` selects Protect with stack9, S8 and 16-step text-to-video. The explicit `protect` setting rejects unsupported requests. The policy reads the actual latent grid and the encoded audio and text lengths. It accepts at least 256 video positions and at most 262,144 valid positions in total. The selector supports 2,048 blocks of 128 keys. Above this limit, auto keeps S8 with dense attention. Auto uses dense stack9 for image or reference conditioning and for a different step count. The separate legacy modes `late384` and `last2` retain their original 4-second grid check.

* S8 predicts video updates in layers 2–37 at zero-based steps 5, 6, 8, 9, 10, 12, 13 and 14. The first and last two layers always run. The order, gain and feedback are 1, 0.65 and 0.7. Audio and text queries are recomputed using cached video KV on hits.
* Protect schedules layers 6–22 at steps 3, 4, 7 and 11, then layers 2–37 at step 15. The log reports 104 visits per rank. A rank with fewer than four local video queries uses dense attention and reports fewer actual sparse calls. All audio and text queries use dense attention. Full shards are evenly sized, with independent padding for compact steps.
* The original 720p 16:9, 25 fps, 4 s and 10 s runs used the frozen 93,600 and 226,800 video-token tables. Other sizes use linear interpolation by video-token count, clamped at the endpoints. These settings are extrapolations from two measured configurations. Timing and quality on other shapes and on this integrated entry require GPU verification. Long Neon uses the actual per-rank row count from 12,289 through 32,767. Other sizes use the stack9 MoE dispatch.
* For CPU checks run `PYTHONPATH=. python tests/b300_shapes.py` and `PYTHONPATH=. python tests/b300_backend.py` with CUDA devices hidden. These exercise routing, eight-process Gloo sharding, cache state and a toy backend with GPU math stubbed out.

### 2. NVIDIA RTX PRO 6000 96 GB (8-GPU Zero-Offload NVFP4 / FP8)

```bash
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend pro6000 --quant nvfp4 --nvfp4-model-path ckpt/RBA-MAGI-2-NVFP4 \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/
```

### 3. Single-Card 1× RTX PRO 6000 96 GB (Two Host DRAM Modes)

```bash
# Mode A: Full In-Memory (zero NVMe I/O during denoising, >= 260 GB Host RAM)
torchrun --nproc_per_node=1 inference/pipeline/entry.py \
    --kernel-backend pro6000 --single-gpu --dram-mode in_memory \
    --nvfp4-model-path ckpt/RBA-MAGI-2-NVFP4 \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/

# Mode B: 64 GB Host DRAM + Direct NVMe Streaming (<= 28 GB Host RSS)
torchrun --nproc_per_node=1 inference/pipeline/entry.py \
    --kernel-backend pro6000 --single-gpu --dram-mode nvme_64g \
    --nvfp4-model-path ckpt/RBA-MAGI-2-NVFP4 \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/
```

Batch execution via [`scripts/run_demo.sh`](scripts/run_demo.sh) supports the same switches (`KERNEL_BACKEND`, `DRAM_MODE`, `QUANT_MODE`, `SPARSE_MODE`, `GPUS`).

## Key Options

| Flag | Values | Description |
| --- | --- | --- |
| `--kernel-backend` | `auto`, `b300`, `pro6000`, `hopper`, `upstream` | Hardware kernel backend (`auto` detects SM100/103, SM120, or SM90). |
| `--b300-step-cache` | `s8` *(default)*, `dense`, `one`..`five` | B300 Cache-DiT step reuse (`s8` = searched S8 plan; `dense` = full 16 steps). |
| `--sparse` | `auto` *(default)*, `protect`, `late384`, `last2`, `off` | B300 uses Protect by default for supported S8 requests. Use `off` for dense attention. |
| `--dram-mode` | `auto`, `in_memory`, `nvme_64g` | Single-card PRO 6000 Host DRAM tier (`in_memory` = zero NVMe; `nvme_64g` = 64 GB RAM + NVMe). |
| `--quant` | `auto`, `nvfp4`, `fp8`, `bf16` | Weight precision for PRO 6000 (`nvfp4` loads `DAGroup-PKU/RBA-MAGI-2-NVFP4` directly). |
| `--resolution` / `--fps` / `--seconds` | `720p`/`540p`, `25`/`12.5`, float | Target clip geometry (supports `--image` I2V, `--reference-groups` R2V, `--samples` JSON batch). |

## Upstream & License

- **Upstream model & reference code**: [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) (`bb7cae9`).
- **Pre-quantized NVFP4 checkpoint**: [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4).
- **License**: Original [`LICENSE`](LICENSE) (MAGI Model Community License Agreement v1.0), [`NOTICE`](NOTICE), and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) are preserved in full.
