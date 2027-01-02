# Scheduling RBA NVFP4 on two RTX 5090 D GPUs

Grouping attention and expert transfers reduced three sampling steps from **150.255 to 135.522 seconds** on one 720p shot. Both audio and video latents matched at all three checkpoints and at the early stop. Starting work on the first group while the next group was in transit gave the largest observed reduction.

We used the [RBA NVFP4 checkpoint](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) in a local C++/CUDA port based on [Tela](https://github.com/sfumato-ai/tela/tree/3852dc3ac4dcd78981f0d4e6a96c258e02575df0). The measurements apply to that port. The [earlier storage study](../README.md) used a different runtime. This contribution leaves the RBA backends unchanged.

## Check the scheduling rules on CPU

From the repository root, run the following with Python 3.10 or newer. It needs only the standard library.

```bash
python3 docs/benchmarks/dual-5090d/tela/schedule.py
```

[The example](schedule.py) checks exact row and head placement using integer markers, tests memory budget boundaries and recomputes paired totals from [sample.csv](sample.csv). Positive percentages mean less elapsed time. The CPU example exercises the scheduling decisions. Measuring CUDA overlap or validating model outputs requires the GPU implementation and inputs, which are outside this report.

## What changed

The host had 96 GB RAM, two NVMe drives and two 32 GB GPUs without direct P2P access. We kept NVFP4 expert storage, W4A16 expert projections, BF16 exchange and dense SageAttention 3 throughout. Rank 0 owns the first floor(N/2) sequence rows and rank 1 owns the rest. The extra row on an odd-length sequence matters when calculating send and receive sizes.

1. **Pipeline sequence parallelism (SP).** Each rank handles 32 query heads and four KV heads. Gather one KV head and its eight query heads at a time. Alternate two buffers and return each result to its original columns. Wait for the previous scatter before reusing a buffer. Every group sees the full valid sequence.
2. **Pipeline expert parallelism (EP).** Across 36 MoE layers, rank 0 reads heads 0–7 from one drive and rank 1 reads 8–15 from the other. Gather inputs in groups of four local heads. Route the first group while gathering the second. Keep top-8 routing per token per head. The first group can return while the second computes.
3. **Start the first gather earlier.** Launch it alongside shared and modality projections. Keep the normalized input live until both projections have read it. Finish both peers' reads of the send area before reusing it for the transpose.
4. **Split only the last return.** Gather 4 + 4, then scatter local heads [0, 4), [4, 6), [6, 8). Submit each scatter after its producing stream has recorded completion. This adds one exchange per MoE layer with the same BF16 payload. If the half-group is odd, return two equal groups. The group offsets refer to heads within one rank.
5. **Size the MoE chunk on each rank.** Start from a feasible plan. For a dual run without unconditional rows, try up to 16,384 local rows. Only grow when the complete candidate scratch layout fits the existing allocation, including at exact equality. Recheck after replanning. Keep head ownership fixed.

For an RBA implementation, the relevant boundaries are the pack and unpack operations in [sm120_comm_graph.py](../../../../inference/backends/pro6000/sm120_comm_graph.py) and the prefetch coordinator in [single_pro6000.py](../../../../inference/backends/pro6000/single_pro6000.py). The measurements do not establish two-card support in either path.

## Sampling comparisons

All shots used two image references, 1280×720, 10 seconds at 12.5 fps, seed 42, Euler, CFG 1 and shifts 7/3. We kept the ten-step schedule and stopped after step 3 or 5. The timer covers sampling only. The text cache was warm. Each variant ran once. The percentages below use sums of unrounded milliseconds per study.

| Study | Change against that study's control | Shots × steps | Control (s) | Changed (s) | Time saved |
| --- | --- | ---: | ---: | ---: | ---: |
| Pipeline | EP groups only | 1 × 3 | 150.255 | 145.285 | 3.31% |
| Pipeline | SP groups only | 1 × 3 | 150.255 | 139.355 | 7.25% |
| Pipeline | EP and SP groups | 1 × 3 | 150.255 | 135.522 | 9.81% |
| Shared | Earlier first gather | 2 × 3 | 269.388 | 264.814 | 1.70% |
| Return | 4 + 4 to 4 + 2 + 2 | 2 × 3 | 263.006 | 260.036 | 1.13% |
| Chunk | Per-rank fit with 4 + 2 + 2 | 2 × 3 | 260.036 | 256.276 | 1.45% |

The station shot had 124,110 packed rows. Maple and rain had 124,084 and 124,204. The last row reuses the previous row's output runs as historical controls. The studies have different baselines, so their percentages cannot be added. The pipeline change also moved primary-rank resident blocks from 37 to 41. Background CPU compilation overlapped some runs. The outer session for EP alone ended with status 143 after the process logged success and wrote all four outputs. One unchanged maple baseline varied by 1.23% across sessions, comparable to the smaller effects here.

We compared audio and video tensors at each stopped step and the final clean prediction within each pair. All matched exactly. That check covers these prefixes of the schedule. Full ten-step visual parity remains untested.

### Five-step memory control

In a separate instrumented maple run, the initial chunks were 8,192 and 14,336 rows. Both reached 16,384 within their existing budgets. Sampling fell from 216.355 to 213.062 seconds. The average last-return peer wait across the 36 layers changed from 1.042 to 0.001 seconds per step on rank 1 and from 0.001 to 0.290 seconds on rank 0. These waits include synchronization and overlap across ranks. The per-step saving was 0.659 seconds.

Adding one more resident head on each GPU alone took **216.723 seconds** and raised each sampled peak by 434 MiB. The fastest single trial combined a larger rank-0 chunk with extra residency on rank 1, only 0.21% ahead of enlarging the rank-0 chunk alone. We kept the per-rank scratch check and left extra residency disabled. All five configurations matched at five checkpoints and the stop output.

## Bounded host caching

Keep up to six pinned read-ahead slots per rank separate from retained CPU heads. Prefer one whole disk-backed head per layer, scanning local heads in descending order. Start with a target of 20 per rank and cap it at 28. This is a cache of layer/head weights, separate from the routing top-k.

- Deduct pending pinned allocations on both ranks from effective available memory. Reserve the dense weight footprint plus the larger of 5 GiB and total RAM minus 90 billion bytes. Charge two head buffers for each additional slot of retained capacity across the two ranks.
- Grow by one after two consecutive checks with the target filled, room for two more pairs, valid swap counters and zero process swap. Suppress new retention on the last step.
- Drop at least four on a staging limit, a reserve shortfall, growing process swap or a system swap-out delta of at least 256 MiB. Reduce further to cover the shortfall. Allow zero. Reset the controller on a new run.

## One long run and a separate decoder check

A single 30-second 720p run completed all ten steps with ten references. We reduced seven background images to 1,408 pixels wide after the original set exceeded the 16,384-token vision budget. Three 1456×816 images stayed unchanged. Sampling took 2,117.41 seconds. The two GPUs peaked at 30,494 and 30,288 MiB in one-second samples. Each rank reported 24 previously retained heads and 23 hits at the last step. System swap-out increased by about 282 MiB, so this is one successful run with some host memory pressure.

That run used TurboVAED and SDR. For 375 requested source frames, temporal alignment produced 377 decoded frames. We split adjacent frame pairs 188/187 across the GPUs with one shared boundary frame, then wrote 750 frames at 25 fps with 30 seconds of audio. Carry the requested duration through interpolation to avoid delivering the alignment padding.

A separate 720p synthetic latent replay compared TurboVAED and the original Wan2.2 decoder. Wan ran on one GPU, preserving its causal state across an initial frame and subsequent batches of four. Both paths used dual-GPU 2× interpolation, single-GPU TrueHDR and one HEVC Main 10 encode. Total post-processing took 14.60 seconds with Turbo and 39.36 seconds with Wan. This replay excludes sampling and makes no visual quality comparison.
