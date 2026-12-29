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
| **`b300`** | 8× NVIDIA B300 (SM103) / B200 (SM100) | B300 uses BF16 `stack9` + **AGY-Hybrid-ShardedKV** (`F0B0`, 1/8 sharded KV, zero `cache-dit`) + **SparseEngine Protect104** + **AGY v5** bit-exact FA4 load balancing for 16-step T2V. B200 retains legacy policy. | `~174.5 GiB/GPU` (`-29.1 GiB` vs replicated KV) |
| **`pro6000`** *(8-GPU)* | 8× RTX PRO 6000 96 GB (`SM120`) | Native `sm_120a` **NVFP4** / **FP8** Tensor Core kernels, 99 KB-SMEM fused `Attention` + 20-step `Sinkhorn` (`mHC`) + zero-sync grouped `MultiHeadMoE` + async PCIe overlap | `~72 GiB/GPU` (zero offload, 40L 482B) |
| **`pro6000`** *(1-GPU, `in_memory`)* | 1× RTX PRO 6000 96 GB (`SM120`) | Single-card 482B NVFP4 inference with **zero NVMe I/O** during denoising (all offloaded MoE shards pinned in Host DRAM + async PCIe H2D double-buffering) | `~80 GiB` VRAM, `>= 260 GB` Host RAM |
| **`pro6000`** *(1-GPU, `nvme_64g`)* | 1× RTX PRO 6000 96 GB (`SM120`) | Single-card 482B NVFP4 inference for **64 GB DRAM** hosts: direct NVMe `safetensors` byte-slice streaming into a 3-slot (`5.06 GiB`) pinned ring + isolated 3-phase Encode / Denoise / Decode | `~80 GiB` VRAM, `<= 28 GB` Host RSS |
| **`hopper`** | 8× H100 / H200 (`SM90`) | Fused FlashAttention with sinks, zero-sync SM90 grouped-GEMM MoE, register-resident Sinkhorn, peer NVLink Qwen restore (`main` / `fp8` branches) | 8× H200 / H100 |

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

### 1. NVIDIA B300 (8-GPU, AGY-Hybrid-ShardedKV + SparseEngine Protect104 + AGY v5 FA4 Rebalance)

```bash
# Default B300 fast mode: stack9 + AGY-Hybrid-ShardedKV (F0B0) + SparseEngine Protect104 + AGY v5 FA4 rebalance
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend b300 --b300-step-cache agy_hybrid --sparse protect --b300-fa4-rebalance v5 \
    --prompt "a red fox running across fresh snow at sunrise" \
    --seconds 10 --resolution 720p --fps 25 --output output/

# Disable cache/sparse for exact bit-identical dense stack9 + AGY v5 FA4 load balancing (or I2V/R2V):
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend b300 --b300-step-cache dense --sparse off --b300-fa4-rebalance v5 \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/
```

Use `requirements-b300.txt` in addition to the base dependencies (`flash-attn-4==4.0.0b20`; `cache-dit==1.5.1` is only needed for `--b300-step-cache s8_legacy`). The reference environment used PyTorch 2.11 with CUDA 13.0 and FlashAttention 2.8.3.post1 alongside FA4. Run one request at a time per worker group.

* **AGY-Hybrid-ShardedKV (`--b300-step-cache agy_hybrid` / `s8`, default)**: Stores only each rank's 1/8th BF16 Video KV shard (`4.33 GiB/GPU` vs `33.8 GiB/GPU` replicated, saving **`29.10 GiB/GPU`** VRAM) and overlaps single-layer async `all_gather_into_tensor` with A/T QKV projection on skipped steps `{5, 6, 8, 9, 10, 12, 13, 14}` (`front=0, back=0`, 320 video blocks). Uses zero-`cache-dit` log-SNR $\lambda_t$ 1st-order capped extrapolation (`video_coeff=0.70, max_ratio=1.5, feedback=0.50`) + `VideoCorrection` (`59.20s → 53.81s` / `-9.1%` vs replicated `s8_legacy`, Audio SNR `+1.09 dB`, Video SNR `13.90 dB`). Alternate presets: `agy_hybrid_v080`, `agy_hybrid_f1b1`, and `s8_legacy` (`Cache-DiT` `front=2, back=2`).
* **SparseEngine Protect104 (`--sparse auto` / `protect`, default)**: Schedules layers 6–22 at steps 3, 4, 7, 11 and layers 2–37 at step 15 (`104` visits/rank, compatible with `front=0/1/2`) using dynamic video-token interpolation between the frozen 4s (`93,600`) and 10s (`226,800`) tables (`256 <= V`, `valid <= 262,144`), plus Long Neon MoE dispatch for per-rank rows `12,289..32,767`. Legacy `late384` and `last2` modes remain selectable.
* **AGY v5 / v4 Bit-Exact FA4 Load Balancing (`--b300-fa4-rebalance {v5,v4,off}`, default `v5`)**: Zero-copy `symm_mem` NVLink water-filling (`TILE_Q=32`, 3-step closed-loop rate calibration + receiver in-place Q projection + split-pointer Triton `_finish_split`), 100% bitwise identical (`max_abs=0.0`) on dense FA4 layers (`120.29s → 117.89s` on 8× B300 250f dense).
* For CPU checks run `PYTHONPATH=. python tests/b300_shapes.py` and `PYTHONPATH=. python tests/b300_backend.py` with CUDA devices hidden.

### 2. NVIDIA RTX PRO 6000 96 GB (8-GPU Zero-Offload NVFP4 Default)

PRO 6000 defaults to the pre-quantized 482B NVFP4 checkpoint [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) (`277.81 GiB`, 37 shards + `configs.json`). Download it ahead of time (recommended), or let `--kernel-backend pro6000` auto-download it into `ckpt/RBA-MAGI-2-NVFP4` on first run (`MAGI2_NO_AUTO_DOWNLOAD=1` disables auto-download):

```bash
# Pre-download the Hugging Face NVFP4 weights (optional; auto-downloaded on first run if omitted)
hf download DAGroup-PKU/RBA-MAGI-2-NVFP4 --local-dir ckpt/RBA-MAGI-2-NVFP4

# 8x RTX PRO 6000 (defaults to NVFP4 via ckpt/RBA-MAGI-2-NVFP4)
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend pro6000 \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/
```

### 3. Single-Card 1× RTX PRO 6000 96 GB (Two Host DRAM Modes)

Uses the same [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) checkpoint (auto-detected under `ckpt/RBA-MAGI-2-NVFP4` or auto-downloaded from Hugging Face on first run):

```bash
# Mode A: Full In-Memory (zero NVMe I/O during denoising, >= 260 GB Host RAM)
torchrun --nproc_per_node=1 inference/pipeline/entry.py \
    --kernel-backend pro6000 --single-gpu --dram-mode in_memory \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/

# Mode B: 64 GB Host DRAM + Direct NVMe Streaming (<= 28 GB Host RSS)
torchrun --nproc_per_node=1 inference/pipeline/entry.py \
    --kernel-backend pro6000 --single-gpu --dram-mode nvme_64g \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/
```

Batch execution via [`scripts/run_demo.sh`](scripts/run_demo.sh) supports the same switches (`KERNEL_BACKEND`, `DRAM_MODE`, `QUANT_MODE`, `SPARSE_MODE`, `GPUS`).

## Key Options

| Flag | Values | Description |
| --- | --- | --- |
| `--kernel-backend` | `auto`, `b300`, `pro6000`, `hopper`, `upstream` | Hardware kernel backend (`auto` detects SM100/103, SM120, or SM90). |
| `--b300-step-cache` | `agy_hybrid` / `s8` *(default)*, `agy_hybrid_v080`, `agy_hybrid_f1b1`, `s8_legacy`, `dense`, `one`..`five` | B300 step cache (`agy_hybrid` = 1/8 sharded KV + log-SNR Lambda F0B0; `s8_legacy` = Cache-DiT F2B2; `dense` = full 16 steps). |
| `--b300-fa4-rebalance` | `v5` *(default)*, `v4`, `off` | Bit-exact B300 FA4 NVLink load balancing (`v5` = closed-loop + in-place Q; `v4` = open-loop water-fill). |
| `--sparse` | `auto` *(default)*, `protect`, `late384`, `last2`, `off` | B300 uses Protect by default for supported S8 requests. Use `off` for dense attention. |
| `--dram-mode` | `auto`, `in_memory`, `nvme_64g` | Single-card PRO 6000 Host DRAM tier (`in_memory` = zero NVMe; `nvme_64g` = 64 GB RAM + NVMe). |
| `--quant` | `auto` *(default → `nvfp4`)*, `nvfp4`, `fp8`, `bf16` | Weight precision for PRO 6000 (defaults to `nvfp4`, auto-loading / auto-downloading `DAGroup-PKU/RBA-MAGI-2-NVFP4`). |
| `--resolution` / `--fps` / `--seconds` | `720p`/`540p`, `25`/`12.5`, float | Target clip geometry (supports `--image` I2V, `--reference-groups` R2V, `--samples` JSON batch). |

## Upstream & License

- **Upstream model & reference code**: [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) (`bb7cae9`).
- **Pre-quantized NVFP4 checkpoint**: [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4).
- **License**: Original [`LICENSE`](LICENSE) (MAGI Model Community License Agreement v1.0), [`NOTICE`](NOTICE), and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) are preserved in full.
