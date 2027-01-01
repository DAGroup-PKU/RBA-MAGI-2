# Streaming RBA-MAGI-2 experts on two RTX 5090 D GPUs

On a 96 GB host, splitting expert reads across two NVMe drives by expert-parallel (EP) rank reduced the first three denoising steps from **247.758 s to 203.843 s** in one paired run. Both layouts requested the same 697.625 GiB of expert data. The compute streams spent an average of **15.30 s less per rank per step** waiting for weights.

This community test used the [RBA-MAGI-2-NVFP4 checkpoint](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) in a **locally modified [LightX2V](https://github.com/ModelTC/LightX2V/tree/5b5d8f83f60f6d1237dcc2dd058d7a6e40b74627) runtime**. The results describe that integration. We did not benchmark the stock RBA or LightX2V backends. This report includes the method and measurements only.

## Where the time went

We ran the single-drive case first, then the split case. Both used two GPUs, the same encoded prompt and three reference images, seed 42, a 1280×720 target at 12.5 fps for 125 frames, and the same six-step schedule. The packed sequence had 128,424 positions, 64,212 per rank. We measured steps 1–3, including the first pass and cache fill. Encoding, process launch and decoding are outside this comparison.

| Denoising step | Single NVMe (s) | Two NVMe (s) | Time saved | Expert rows read, both layouts | Field ranges |
|---|---:|---:|---:|---:|---:|
| 1 · measure coverage | 87.809 | 70.388 | 19.84% | 144,935 | 11,488 |
| 2 · fill resident heads | 80.642 | 68.564 | 14.98% | 145,940 | 8,000 |
| 3 · reuse resident heads | 79.308 | 64.891 | 18.18% | 132,454 | 6,568 |
| **Total** | **247.758** | **203.843** | **17.72%** | **423,329** | **26,056** |

Each step uses the slower rank's elapsed time through the update and finite-value check. Totals and percentages use unrounded measurements. The single-drive job was interrupted after both ranks had logged step 3. The split job exited at that boundary. This gives one observation per layout with a fixed run order. Thermal state, page cache and background I/O can affect the result. The 17.72% reduction applies only to this three-step window.

| Mean seconds per rank per step | Single | Split | Reduction |
|---|---:|---:|---:|
| Worker time loading selected expert rows | 46.024 | 30.890 | 32.88% |
| Host time waiting for the reader's future | 45.329 | 30.173 | 33.43% |
| Compute-stream gap waiting for expert readiness | 32.679 | 17.382 | 46.81% |

We summed intervals within each rank and step, then averaged six observations per layout. The CUDA event pair brackets the host's wait for the reader and the compute stream's wait for the copy-ready event. It measures the gap exposed on that stream, including host submission delays and unfinished copies. These intervals overlap. Adding them would double-count work. They do not isolate SSD latency, device-wide idle time or NCCL time.

The Linux block counters showed **740.549 / 1.360 GiB** read on drives A / B with single-drive expert storage and **390.778 / 351.182 GiB** with the split. These device-wide counters include backbone reads, read-ahead and unrelated activity. Expert rows, selected ranges, resident head counts and cache hit counts matched for every rank and step. Both ranks held 27 heads each by step 2. Step 3 had 6,904 and 6,901 expert-row hits.

## Workstation and placement

- Two GeForce RTX 5090 D GPUs with 32 GB each (SM120), Ryzen 9 9950X, 96 GB host RAM, Linux.
- Two Samsung 9100 PRO 1 TB SSDs, each reporting PCIe 5.0 ×4. The OS runs on drive B. The 34.81 GiB non-routed shard stays on drive A.
- Python 3.12, PyTorch 2.11.0+cu130, Triton 3.6.0 and NCCL 2.28.9. The local SM120 build includes changes to [SageAttention 3](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5) for attention sinks.

The checkpoint has 36 MoE layers (02–37). Each layer has 16 heads with 256 routed experts each. Each token selects eight experts per head. One packed expert occupies 1.6875 MiB including scales. A head is 432 MiB and a two-head part is 864 MiB. Even half of the 243 GiB routed weights exceeds one GPU's capacity.

| Worker | Heads in **every** MoE layer | Checkpoint parts | Single | Split | Packed payload |
|---|---|---|---|---|---:|
| Rank 0 | 00–07 | 0–3 | A | A | 121.5 GiB |
| Rank 1 | 08–15 | 4–7 | A | B | 121.5 GiB |

Splitting each layer lets the two workers read the **same layer concurrently** from separate devices. Alternating complete layers would send both workers to the same drive for each layer.

For the timing experiment we copied only rank 1's tensor ranges to sparse files on B, kept their original offsets, verified every copied byte, and redirected rank 1's file reads. Before each run we requested eviction of the relevant files with `POSIX_FADV_DONTNEED`. This is advisory. We left the global page cache alone.

For deployment we wrote two standard SafeTensors files per layer, 3.375 GiB of payload each. Each file holds four parts with both packed projections and both sets of swizzled scales. The loader resolves names through `model.safetensors.index.json` and reads each file's own header for offsets. For example, layer 12 uses `MAGI-2-L12-H00-07.safetensors` on A and `MAGI-2-L12-H08-15.safetensors` on B. Both drives are required. We preserved the tensor bytes without requantizing.

## How the local runtime works

Items 1–13 describe the shared workflow. The storage comparison timed only denoising and varied item 14. The timings above cannot assign an individual speedup to the other items.

| # | Technique | Implementation detail |
|---:|---|---|
| 1 | Separate process stages | Run BF16 Qwen3.5-27B and reference encoding, two-rank denoising, then Wan video and EAR audio decoding in separate processes. Release each stage's CUDA context before starting the next. |
| 2 | Reuse joint conditioning | Check the prompt, reference bytes and order, encoder version and codec metadata before reusing text and reference features. Keep the denoising schedule independent of this cache. |
| 3 | Stream the backbone | Load non-routed weights by transformer block, keeping the original FP32 routers. The non-routed shard alone exceeds one card's memory. |
| 4 | NVFP4 weights with W4A16 projections | Move packed E2M1 weights and swizzled E4M3 scales to the GPU. Unpack both projections once per head per invocation, undo the 1024 gain and interleave gate and up rows. Reuse the BF16 weights across token chunks. |
| 5 | Bound token workspace | Chunk long reference-conditioned projections at 16,384 positions and per-head routing and expert work at 4,096. Keep the global token order for recombination. |
| 6 | SageAttention 3 with sinks | Pack the eight query heads sharing a KV head in spans aligned to 128 rows. Write the row log-sum-exp for centered keys, recover `logZ = LSE + scale * dot(Q, mean(K))` and apply `sigmoid(logZ - sink)`. Exclude padding from the valid length. |
| 7 | Fused backbone operations | Reuse LightX2V kernels for Q/K normalization, rotary embeddings, parallel packing and four-stream mHC pre-normalization and Sinkhorn mixing. |
| 8 | Reuse routing decisions | Route once per chunk. Send stacked counts to the host once per MoE layer to plan reads. Reuse the routing indices for grouped projections with fused gate/up and SwiGLU, then combine weighted results in FP32. |
| 9 | BF16 sequence parallelism | Divide 32 local query heads into four exchanges of 8 Q / 1 K / 1 V heads each. Pipeline communication with attention work. |
| 10 | BF16 expert parallelism | Split eight local heads into groups of four. Overlap dispatch with the shared expert and returns with the modality-specific branch. Issue returns in the same group order on both ranks even when cache hits reorder computation. |
| 11 | Read after routing | Read contiguous runs of missing rows from four fields. Skip unselected gaps except when filling a complete resident head. Use the OS page cache, with bounded background page reclamation, no fixed host expert pool and zero cross-layer prefetch. |
| 12 | Separate host and GPU buffers | Rotate three pinned host slots and two GPU slots per rank on a dedicated copy stream. Protect host reuse with the DMA completion event and GPU reuse with the compute completion event. Packed staging costs 1,296 MiB on the host and 864 MiB on the GPU per rank. |
| 13 | Adaptive per-layer residency | Measure first-pass memory and distinct expert coverage. Admit each layer's best local head before considering second heads. Fill all 256 rows on step 2, reuse from step 3 and evict lower-priority heads under pressure. The 30 GiB per-device target includes other users of GPU memory. |
| 14 | Place files by EP rank | Map each head to its owning drive using the table above. Keep routing, precision, slot counts and residency policy fixed. Both ranks stream through pinned host memory. |

The attention kernel's internal FP4 operations, the checkpoint's NVFP4 representation and the BF16 activations on the interconnect are separate choices. All steps ran without Taylor prediction or skipping. In this loader, filtering rows reduces storage reads. Nonresident heads still use full packed buffers for host-to-device transfer and unpacking.

<details>
<summary>Local LightX2V request used for both storage runs</summary>

These settings belong to the local integration. The probe measured the first three steps while leaving `steps` at 6. With `prefetch_layers` at zero, the host target does not cap system memory.

```json
{
  "resolution": "720p",
  "aspect_ratio": "16:9",
  "seconds": 10.0,
  "fps": 12.5,
  "steps": 6,
  "seed": 42,
  "hot_experts_per_rank": null,
  "gpu_target_gib": 30,
  "precision": "w4a16",
  "attention": "sage_attn3",
  "taylor_skip_steps": [],
  "host_target_gib": 80,
  "prefetch_layers": 0,
  "staging_slots": 2,
  "gpu_placement": "layer",
  "optimize_transfers": true,
  "reference_chunk_size": 16384
}
```

</details>

## Full renders on the original single-drive layout

These seven runs predate the storage split. Each used three reference images, 12.5 fps and seed 42. A–C each used identical conditioning within their 10/16-step pair. D was a separate continuous shot at **848×480** with 377 frames (30.16 s). It establishes one working duration at that resolution. We have no completed 30-second 720p render.

| Clip | Size | Frames | Positions | Steps | Feature cache | Encode (s) | Sample (s) | Decode (s) | Total (s) | Mean step 3 onward (s) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| A | 1280×720 | 125 | 128,424 | 10 | miss | 29.19 | 827.52 | 17.90 | 874.61 | 80.45 |
| A | 1280×720 | 125 | 128,424 | 16 | hit | 0.89 | 1304.61 | 17.30 | 1322.80 | 80.40 |
| B | 1280×720 | 49 | 59,626 | 10 | hit | 0.87 | 624.94 | 8.94 | 634.75 | 60.30 |
| B | 1280×720 | 49 | 59,626 | 16 | miss | 23.34 | 1002.00 | 9.67 | 1035.01 | 60.52 |
| C | 1280×720 | 29 | 41,504 | 10 | miss | 21.92 | 585.83 | 7.55 | 615.30 | 56.05 |
| C | 1280×720 | 29 | 41,504 | 16 | hit | 0.89 | 919.94 | 6.97 | 927.80 | 56.04 |
| D | 848×480 | 377 | 165,248 | 16 | miss | 24.08 | 1527.00 | 22.87 | 1573.95 | 93.90 |

Stage wall times include process startup and cache checks. Use the sample column to compare step counts because the feature cache affects total time. [All 94 denoising steps](single-drive-steps.csv) include per-rank times, resident heads, cache hits, combined expert traffic and peak PyTorch allocations. The latter exclude memory used outside the allocator.

## Checks and limits

- We compared all 1,152 routed tensors (243 GiB) byte for byte and reconstructed all 36 original file SHA-256 values from the new shards and original headers. Separate indexed reads covered three expert rows in all 576 layer/head pairs, across four fields each.
- BF16 expert-parallel exchange in groups of 4 + 4 matched the eight-head path bitwise at 1, 127 and 2,051 positions. For layer 2, all 16 W4A16 heads matched full reads bitwise on synthetic activations during cache fill, hit and reload after eviction.
- Grouped sequence parallelism matched the ungrouped SageAttention 3 path bitwise in four local checks, including 64,212 positions per rank. These checks address the local execution paths. They do not establish perceptual parity with BF16 model weights.
- The deployed two-file layout passed 133 local tests and two subtests. A separate **three-step schedule** reached audio and video latents on both drives, with step times of 71.7, 66.7 and 63.9 s. This smoke test had different timesteps from the six-step schedule above. No full paired dual-drive render was measured.

### Long sequences on two GPUs

We tested the [64-bit mHC output indexing change in LightX2V #1875](https://github.com/ModelTC/LightX2V/pull/1875) on the split drives after the storage comparison. MAGI-2 Base stores `4 × 6,144` elements per position. The first length that exceeds the signed 32-bit offset range is **87,382 positions per rank** (`floor(2^31 / 24,576) + 1`). Count the full packed sequence, including audio, text, references and padding.

We applied the one-line change to widen the token index before multiplication, then removed the old length check in our local sampler. We also reused the 16,384-position projection chunks for long text-only requests. SageAttention 3, W4A16 and BF16 communication stayed the same.

At 1280×720, 12.5 fps and seed 42, a 10-second, two-image replay (62,047 positions per rank, 10 steps) matched the original video and audio latents and aggregate routing counts exactly. Both runs peaked at **24.76 GiB of PyTorch allocations per GPU** with 28 resident heads per rank. The highest sampled device usage was 29.92 GiB in both runs.

For longer requests we set `steps=1`, which disables expert residency in this loader. Each check used the same resolution, frame rate and seed. We stopped before decoding.

| Target | Images | Positions per rank | Denoising result | Peak PyTorch allocation per GPU |
|---|---:|---:|---|---:|
| 15 s | 2 | 90,958 | All 40 layers completed | 16.76 GiB |
| 20 s | 0 | 115,644 | All 40 layers completed | 20.42 GiB |
| 30 s | 2 | 175,881 | CUDA ran out of memory in the first MoE layer | — |

At 175,881 positions, both in-place and separate-output mHC calls matched an 8,192-position chunked reference exactly. The full model failed when launching `_ranked_up_swiglu_kernel` on both ranks. The one-step memory readings exclude resident heads, so compare them separately from the 10-step replay.

### Earlier experiments

On an earlier single-drive build, switching SageAttention 2 to 3 reduced the first five steps of a 16-step run from 409.1 to 373.8 s. A later cleanup that removed gap-spanning reads and speculative pre-routing loads took 413.0 s for that window, **10.49% longer** than the earlier SageAttention 3 build. Several changes landed together, so we cannot attribute that regression to any one change.

A separate six-step trial kept sequence parallelism in BF16 and quantized remote expert-parallel activations to NVFP4. Step totals fell from 442.9 to 438.3 s (1.04%), but the generated outputs changed. We kept BF16 for both exchanges.

<details>
<summary>Short trials with other baselines and techniques we left out</summary>

Each row below covers a single three-step comparison. The video latents, audio latents and aggregate routing counts matched byte for byte within each pair. The baselines vary and the effects cannot be added. Small differences may be run-to-run noise.

| Earlier workload | Change | Before (s) | After (s) | Used now |
|---|---|---:|---:|---|
| FlashInfer, three images | Group sequence-parallel transfers | 192.1 | 186.7 | Yes |
| FlashInfer, three images | Group EP transfers | 192.1 | 186.5 | Yes |
| FlashInfer, three images | Separate host and device slots | 192.1 | 189.6 | Yes |
| FlashInfer, three images | Read across small unselected gaps | 192.1 | 190.6 | No |
| FlashInfer, three images, other optimizations enabled | Replace two-layer file prefetch with demand reads | 237.1 | 182.8 | Yes |
| SageAttention 2, text only | Load heads speculatively before routing | 153.696 | 152.615 | No |
| SageAttention 2, text only, speculative loads enabled | Spread resident heads across layers | 152.615 | 150.669 | Yes, with speculative loads disabled |

We also evaluated three ideas from the [SM120 implementation](https://github.com/DAGroup-PKU/RBA-MAGI-2/tree/8da40038bfa64eda1ca3d712668672661be3e97d/inference/backends/pro6000) in the local runtime. None entered the measured storage configuration.

- Releasing the packed GPU slot after unpacking changed a six-step run from 448.2 to 446.3 s. Video and audio latents and aggregate routing counts matched.
- A tiled W4A16 projection with a 32,768-token chunk took 91.87 ms versus 55.84 ms for the local unpack-then-project path, averaging per-head medians across six real heads. Outputs differed numerically. This comparison used our own routing and combination code and covers only the head test.
- Reusing workspace, reducing copies and caching static conditioning within a request changed the first four steps from 302.7 to 304.6 s. The run stopped during step 5.

</details>

## Recalculate the storage comparison

[The storage table](storage.csv) has one row per layout, step and rank. The drive columns use rank 0's observation window once per step. The plan digest covers the ordered list of layer, global head and half-open row ranges, serialized as compact JSON arrays. We checked the underlying lists for equality before exporting these summaries. The data support recalculation of the measurements. Exact regeneration of the workload would also require the local runtime and original conditioning.

Run this with Python in the directory containing the CSV files.

```python
import csv
from statistics import mean

with open("storage.csv", newline="") as source:
    data = list(csv.DictReader(source))

def summarize(layout):
    rows = [r for r in data if r["layout"] == layout]
    pairs = [[r for r in rows if int(r["step"]) == i] for i in (1, 2, 3)]
    assert all(sorted(r["rank"] for r in pair) == ["0", "1"] for pair in pairs)
    elapsed = sum(max(float(r["elapsed_s"]) for r in pair) for pair in pairs)
    gap = mean(float(r["ready_gap_s"]) for r in rows)
    plans = {(r["step"], r["rank"]): r["plan_sha256"] for r in rows}
    return elapsed, gap, plans

single, gap_a, plans_a = summarize("single")
dual, gap_b, plans_b = summarize("dual")
assert plans_a == plans_b
print(f"Step total  {single:.3f} -> {dual:.3f} s  ({1 - dual/single:.2%} less)")
print(f"Ready gap   {gap_a:.3f} -> {gap_b:.3f} s  ({1 - gap_b/gap_a:.2%} less)")
```

## Follow-up on two 32 GB GPUs

Can the next layer's experts reach the GPU before the layer needs them? We adapted the [PRO 6000 host ring](../../../inference/backends/pro6000/single_pro6000.py) and [chunked QKV projection](../../../inference/backends/pro6000/single_pro6000_fast_ops.py) to the two-rank LightX2V setup. The [step measurements](followup-steps.csv) below use the split drives throughout. The earlier single-drive comparison keeps its original settings.

We used the same four encoded image references across each pair, 10 seconds at 12.5 fps, seed 42, SageAttention 3, W4A16 experts and BF16 SP/EP. We stopped a ten-step Euler schedule after step 4 or 5. Each row below compares two separate runs of the local runtime.

| Change | Resolution | Window | Observation |
| --- | --- | --- | --- |
| Read whole heads ahead across layers | 896×512 | Steps 3–4 | Mean step time fell from 50.45 to 40.93 s (18.9%). Mean GPU wait per rank fell from 21.53 to 3.40 s. |
| Use two readers per drive instead of one | 896×512 | Steps 3–5 | Mean step time rose from 40.82 to 42.84 s. Both runs read about 210.28 GiB per step. |
| Project QKV in chunks and scatter after RoPE | 896×512 | Step 1 | Peak PyTorch allocation per GPU fell from 8.854 to 8.137 GiB. The two GPUs subsequently retained 80 heads in total, up from 77. |
| Cache packed heads in pageable host memory | 1280×720 | Steps 1–5 | The two drives read 1,071.27 GiB versus 1,140.30 GiB (6.05% less). Sampling took 299.59 s versus 298.67 s. |

### What made a difference

- **Read timing.** The baseline read selected rows after routing. Each new reader filled six pinned 432 MiB slots per rank in layer order, skipping heads already ready on the GPU. Two device slots handled transfers. Routing still selected eight experts per head per position. Pinned staging doubled from 2.53 to 5.06 GiB across the two ranks. Both granularity and scheduling changed. The four-step system swap-out counter increased by 207.52 MiB with the ring versus zero in the baseline. These counters cannot attribute the change to one process. In the separate reader test, mean head read latency increased from 142 to 266 ms with two readers. This comparison concerns whole heads on these two drives.
- **Projection memory.** Each rank had 37,613 positions. We projected up to 16,384 rows at a time and wrote normalized, rotated Q/K and the corresponding V directly into the BF16 exchange buffer. Attention still covered the whole sequence. The peak reduction matched the 734.63 MiB full projection. Later steps used the space for more resident weights. Against a repeat baseline at comparable read latency, steps 3–5 averaged 40.64 versus 40.79 s, too close to claim a speedup.
- **Host cache.** Each rank retained packed weights during normal reads, excluding GPU allocations including pending fills. We started at 20 heads per rank, allowed one more after two passes with headroom and backed off by at least four on pressure, down to zero. We reserved one copy of the dense shard and at least 5 GiB against MemAvailable. A system swap-out delta of 256 MiB per pass or an increase in worker VmSwap also triggered backoff. These are workstation-specific heuristics. We observed 20, 20, 21, 21 and 22 heads per rank, with 163 total cross-step hits. The ceiling of 28 was never reached. Worker VmSwap was zero at every step end, while system swap-out totaled 0.02 MiB.

### Reading the measurements

Compare variants within each CSV group. Step time takes the slower rank through the scheduler update. The earlier probes include a finite-value check, and the cache trial used a synchronized update with a separate monitor. Startup, encoding and decoding are excluded. GPU wait covers obtaining weights and waiting for the copy, and can overlap other work. NVMe counters cover both devices system-wide as observed by rank 0. Logical reads and head counts sum both ranks. Peak allocation takes the larger GPU value, cumulative through step 2 and reset per step thereafter. Swap-out includes zram and unrelated processes. Empty cells indicate unreported metrics.

Video latents, audio latents and cumulative routing counts matched by SHA-256 for each rank and paired step. These short trials used one run per variant. Cache state, background traffic and profiling can affect timing. The percentages use different baselines and cannot be added. Full renders and longer memory limits remain unverified for these changes.
