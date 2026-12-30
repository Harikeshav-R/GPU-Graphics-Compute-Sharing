# E03 — do separate Vulkan graphics and compute queues run two chains in less than serial time?

**2026-12-29 · Verdict: Inconclusive ([outcomes](#outcomes)).** Preregistered before collection; amended the same day, still before collection, to match the implementation protocol and, after the attempt 1 gate stop, to correct the compute-capability gate. Base revision `e6359bc`; local changes: this record and `research/queue/`. The record as submitted is each attempt's `QUEUE.submitted.md`; statements below the outcomes are the preregistration. Follow-up: [E04](LAUNCH.md). A controlled comparator using Vulkan graphics and PTX embedded in Vulkan. It is **not** native CUDA with OpenGL, the [project target](PLAN.md).

The amendment changes the recurrence (one shared map in place of two), seed derivation, fragment output (storage buffer in place of a colour attachment and copy), record format, directory and gate details. Arms, calibration window, repetition counts, thresholds and verdicts are unchanged.

## Outcomes

### Attempts

| Attempt | Job | Result | Evidence |
| --- | --- | --- | --- |
| 1 | pilot only | gate stop (host exit 2), zero trial rows; [details](#attempt-1--gate-stop-no-trials) | [`data/attempt1`](queue/data/attempt1/SHA256SUMS) |
| 2 | OSC Ascend `debug-nextgen`, one A100-PCIE-40GB, driver 580.95.05, submitted 2026-12-29T23:50:22Z, completed, exit 0, 12 s, no retry | pilot plus five restarts complete; **Inconclusive** | [`data/attempt2`](queue/data/attempt2/SHA256SUMS), [commands](queue/data/attempt2/commands.txt), [environment](queue/data/attempt2/env.txt), [job log](queue/data/attempt2/job.log), [run status](queue/data/attempt2/out/status.json) |

Attempt 2 method: the preregistered protocol below, with the amended capability gate (CUDA reports 8.0; the Vulkan field reads 8.2, logged only). Graphics family 0, compute-only family 2. Locked rounds: graphics 1,048,576, PTX 524,288. Rows: 239 pilot, 72 per restart. No validation layers.

### Verdict

[Observation] All five restarts fail one validity rule, `max(P,G)/min(P,G) ≤ 2` (2.148–2.149), so the preregistered verdict is **Inconclusive**. It is not a negative scheduling result. Restart medians, ms:

| Restart | `G` | `P` | `S_GP` / `S_PG` | `D_GP` / `D_PG` | `D/S` | `D/Σ` | max skew |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 11.562 | 5.382 | 16.942 / 16.943 | 11.563 / 11.566 | 0.6827 | 0.6826 | 0.013 |
| 1 | 11.561 | 5.382 | 16.943 / 16.944 | 11.564 / 11.566 | 0.6827 | 0.6826 | 0.008 |
| 2 | 11.562 | 5.381 | 16.944 / 16.943 | 11.564 / 11.568 | 0.6828 | 0.6828 | 0.012 |
| 3 | 11.561 | 5.380 | 16.940 / 16.941 | 11.564 / 11.567 | 0.6828 | 0.6828 | 0.011 |
| 4 | 11.563 | 5.384 | 16.943 / 16.948 | 11.565 / 11.571 | 0.6829 | 0.6827 | 0.015 |

The other validity rules pass: solo medians within 5–25 ms, serial medians within 0.02% of `Σ`, skew at most 14.6 µs, all 13,735 active output words in 599 rows equal to the CPU calculation, and the wrong seed rejected on both sides in all six processes.

[Observation, exploratory] In every restart both dual medians are about equal to `G` alone and below both 0.8 thresholds. The failed rule means this **is not** Candidate compression, and it shows neither concurrency nor a mechanism.

### Anomalies

- [Observation] PTX was locked at a pilot median of 8.14 ms but ran at 5.38 ms in the study. Within calibration, the last graphics step fell from 13.09 to 11.56 ms over its seven runs, and the last PTX sample was 7.59 ms.
- [Observation] SM clock read 210 MHz before the pilot and 1410 MHz in every later snapshot.
- [Inference] The clock was still ramping during calibration, PTX first, which left the solo ratio above 2. Clocks during individual trials were not sampled.
- [Observation] Warm-up block 0 `dual_pg` was about 1.46× its median in restarts 0 and 2; warm-ups are excluded from medians.
- `manifest.sha256` inside the archive lists `QUEUE.md`, which has no counterpart in `research/queue/`; its hash equals that of `QUEUE.submitted.md`.

### Independent checks

- **Separate reducer and replay** ([`reduce.py`](queue/independent/reduce.py), [`replay.c`](queue/independent/replay.c), [result](queue/independent/attempt2.json)), written from this record and not from `analyze.py` or `run.py`: same verdict, no problem apart from the solo ratio; schedule, seeds, calibration stop rule, lock, checksums and all outputs agree. From `queue/independent/`: `python3 reduce.py ../data/attempt2`.
- **Gate amendment review**, read-only, before attempt 2: the [v1.4.304 header](https://github.com/KhronosGroup/Vulkan-Headers/blob/v1.4.304/include/vulkan/vulkan_beta.h) declares the minor field first and the host reads both fields by name, so `8.2` is what the driver wrote; its meaning stays unknown. The hardware gate uses [`cuDeviceGetAttribute`](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html).

### Reproduction

Use the archived submitted sources, not the working tree, which later work changes. From `research/queue/`; needs Python 3 and a C++17 compiler, no GPU:

```sh
tmp=$(mktemp -d)
tar xzf data/attempt2/source.tar.gz -C "$tmp"
cp -R data/attempt2/out "$tmp/out"
(cd "$tmp" && python3 -B analyze.py out && shasum -a 256 out/summary.json)
```

[Observation] The digest matches [`analysis.sha256`](queue/data/attempt2/analysis.sha256). `analysis.sha256` and `out/summary.json` were written after collection and are not in the raw `SHA256SUMS`. The `host` and `kernel.cubin` binaries are recorded by hash only.

## Question and hypothesis

In one process and one `VkDevice`, does submitting a fragment chain to a graphics queue and a PTX chain to a compute queue take materially less time than completing them one after the other?

**Hypothesis:** dual-queue submission compresses two independent, verified serial dependency chains relative to forced serial execution. Vulkan permits such overlap across queues but does not promise it.

## Basis

- [Source claim] [`VK_NV_cuda_kernel_launch`](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_cuda_kernel_launch.html) is a provisional, unratified extension (revision 2) that loads PTX and launches it from a command buffer ([`vkCmdCudaLaunchKernelNV`](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdCudaLaunchKernelNV.html), allowed on compute or graphics queues). The page makes no simultaneity claim.
- [Observation] [E02 capability checks](PROGRESS.md) saw the extension listed on the tested Ascend A100 (driver 580.95.05, Vulkan 1.4.312). Feature bits, queue families and dispatch are **untested**. See also [the source review](SUPPORT.md).

## Attempt 1 — gate stop, no trials

[Observation] The pilot matched the device UUID and extension revision 2, then stopped because the Vulkan CUDA-launch properties reported compute capability fields `8.2` where the gate required `8.0`. The host exited with status 2; no kernel or draw ran and there are zero trial rows. This is not a scheduling result. Sanitized artifacts: [host log](queue/data/attempt1/out/pilot.stderr), [run status](queue/data/attempt1/out/status.json), [submitted record](queue/data/attempt1/QUEUE.submitted.md) and [checksums](queue/data/attempt1/SHA256SUMS).

**Amendment before attempt 2:** only the source of the compute-capability gate changes; decision criteria do not. The pinned [Vulkan 1.4.304 specification](https://github.com/KhronosGroup/Vulkan-Docs/blob/v1.4.304/chapters/limits.adoc#L4937) defines the two Vulkan fields as the version of the "compute code", not explicitly CUDA compute capability. What `8.2` means here is unknown, so the fields are recorded as a diagnostic and not gated.

## E03a — gates (correctness only, no timing claims)

Stop at the first failure and record it; a failed gate is not a negative scheduling result.

1. **Device:** exactly one CUDA-visible device; its UUID matches all 16 bytes of `VkPhysicalDeviceIDProperties.deviceUUID`; non-MIG; Vulkan 1.2 or later.
2. **Features:** `VK_NV_cuda_kernel_launch` enumerated with a revision equal to the build header's, `cudaKernelLaunchFeatures` true, CUDA compute capability exactly 8.0 from `cuDeviceGetAttribute` (`CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR`/`MINOR`) on the sole, UUID-matched CUDA device (the Vulkan property fields are logged only), `bufferDeviceAddress` (PTX output pointer) and `fragmentStoresAndAtomics` (fragment storage write).
3. **Queues:** queue 0 of the first graphics-capable family and queue 0 of the first compute family **without** the graphics bit. Either missing: stop. Equal priority; record the chosen families.
4. **Outputs:** each side alone, two seeds × round counts 16 and 1024, every active output equal to the CPU calculation. PTX writes 32 lanes; the fragment writes one word.
5. **Oracle rejection:** in each process, the first trial of each side must reject values computed from a deliberately wrong seed (input seed ⊕ `0x40000000`).

No validation layer is available on the target, so API usage is **not** layer-checked.

## E03b — timed study

### Workloads

Both sides run the same step `n` times in `uint32` arithmetic:

```text
x ^= x >> 16;
x = x * 1664525u + 1013904223u;
```

- **PTX:** one block, one warp of 32 lanes; lane `ℓ` starts at `seed + ℓ` and writes its final value. Compiled from `kernel.cu` for `sm_80`.
- **Fragment:** no attachments; a single covered fragment starts at `seed ⊕ 0x80000000` (lane 0) and writes its final value to a storage buffer. The flipped bit makes cross-wired inputs or buffers detectable. This exercises a fragment shader, not full rendering.
- Each trial has one common recorded `seed`, supplied at run time with the round counts. The chains are independent: no shared resources, semaphores or cross-queue barriers.
- Separate command buffers, fences and host-coherent buffers, allocated with the device-address flag. Every command buffer ends with a barrier from all-commands memory writes to host reads. There is no image copy.
- Active outputs are poisoned before each trial and checked after it against an exact CPU calculation, warm-ups included.

### Calibration and lock

One separate pilot process runs the gate controls, then calibrates PTX and then graphics solo: start at 16 rounds, at most 24 doublings, 2 warm-up and 5 measured runs per count, until the median is within **8–16 ms** inclusive. A median above 16 ms or reaching the cap stops the study. Lock `N_P`, `N_G` and binaries before the study; no retuning after seeing serial or dual timings. Pilot data are retained but are not study data.

### Arms and schedule

Five independent process restarts (`r` = 0–4), each with blocks `b` = 0–11; blocks 0–1 are warm-up and 2–11 measured. Each block runs every arm once.

| CSV arm | Here | Submission |
| --- | --- | --- |
| `gfx`, `ptx` | `G`, `P` | graphics solo; PTX solo |
| `gp`, `pg` | `S_GP`, `S_PG` | submit first, **host-wait its fence**, submit second, wait (order as named) |
| `dual_gp`, `dual_pg` | `D_GP`, `D_PG` | submit both in that order, then wait for both fences |

Let `out(s)` be the first SplitMix64 output from state `s`, and `key = out(out(42 + r) + b)`. The block order is a Fisher–Yates shuffle of `[gfx, ptx, gp, pg, dual_gp, dual_pg]` (for `i` = 5 down to 1, swap with `j = next() mod (i + 1)`) using the SplitMix64 stream seeded with `key`. An arm's `seed` is the low 32 bits of `out(key + 1 + a)`, where `a` is its index in that unshuffled list.

### Measurement and records

- **Primary:** host monotonic clock from immediately before the first `vkQueueSubmit` until the fence wait for all the arm's work returns (`elapsed_ns`).
- **Submission skew** of a dual trial (`skew_ns`): return of the second submit minus entry of the first; other arms record 0. Only these differences are stored, not submit timestamps.
- Finite fence timeout (2 s). Any API error, device loss, timeout or output mismatch ends the run; retain what was collected. No replacement trials, outlier removal or exclusions.
- CSV columns: `block,arm,seed,gfx_rounds,ptx_rounds,elapsed_ns,skew_ns,gfx_checked,ptx_checked,words`. Row order is block position. `seed` is the original value, before the graphics bit flip. `words` holds the actual active outputs as colon-separated decimal `uint32`: graphics first, then the 32 PTX lanes. The analyzer recomputes the oracle and the schedule from these.

### Preregistered verdict

Per restart, take the median of the 10 measured blocks for each arm. Let `D = max(D_PG, D_GP)` (slower dual), `S = min(S_PG, S_GP)` (faster serial), `Σ = P + G`.

**Validity, in every restart:** all gates pass and all outputs are exact; `P` and `G` each within 5–25 ms and `max(P,G)/min(P,G) ≤ 2`; `S_PG` and `S_GP` each within 10% of `Σ`; every measured dual trial has skew below 10% of `min(P,G)`.

| Verdict | Condition |
| --- | --- |
| **Candidate compression** | valid, and `D ≤ 0.8·S` **and** `D ≤ 0.8·Σ` in all five restarts |
| **Criterion not met** | valid, and no restart meets both inequalities |
| **Mixed** | valid, and only some restarts meet both |
| **Inconclusive** | any validity condition fails, or data are missing or invalid |

Report per-restart medians for all six arms, ratios, skews and the raw samples. Do not pool restarts to rescue a verdict. These are decision thresholds, not statistical confidence bounds.

## What a result would and would not show

A candidate says the dual-queue arrangement finished both verified chains materially sooner than serializing them, on this stack. It supports **no per-chain or overlap claim**: not simultaneous instruction issue, SM co-residency, either chain's own duration, or the mechanism. Failing the criterion does not show time slicing.

- **Clocks and rates:** clocks and power are not controlled, and each chain's execution rate inside a dual arm is not measured. A clock or rate change under combined load could produce or hide compression. Read-only clock records before and after a restart do not rule this out.
- **Pipeline:** a single fragment (the hardware may run helper invocations) says nothing about geometry, raster, ROP or realistic shader occupancy.
- **Overhead:** serial arms include a host round trip; times include submission and wake-up latency.
- **Optimizer:** compilers may unroll or restructure loops; exact outputs prove the values, not the executed instruction stream or cost per round. Identical source does not imply identical machine code or equal round counts.
- **Topology:** one process, one device, two queue families, one warp. Not two processes, a CUDA-runtime context, PyTorch, OpenGL or RLinf. Placement across SMs is unobserved, and nothing bears on full-load throughput or isolation.

## Alternatives considered

- **Native CUDA/GL release-phase sweep** (the [E02 follow-up](PLAN.md)): stays on the target APIs and can test whether the gap cadence follows the release phase, but cannot certify sharing. Still needed; E03 does not replace it.
- **Cross-API heartbeat** (shader and kernel spin-waiting on each other's flags): rejected. It risks a hung or watchdog-killed context, depends on mid-execution memory visibility that is not guaranteed for the GL path ([detector review](DISCRIMINATOR.md)), and preemption can let it progress under time slicing anyway.

## Implementation plan

All new code is in `research/queue/`; E01/E02 sources stay untouched.

1. `kernel.cu` (compiled to PTX with `nvcc`), `quad.vert`, `chain.frag`. The target has no GLSL compiler: `build_shaders.sh` produces SPIR-V on a workstation with a pinned glslang and records `shaders.sha256`.
2. `common.hpp`, `host.cpp`, `graphics.cpp`, `ptx.cpp`, `build.sh`: gates, allocations, recording, trials and in-process oracle.
3. `run.py`: pilot, then five fresh processes with the schedule above; preserves partial output and logs provenance.
4. `analyze.py`, `test_analyze.py`: independent schedule, oracle and verdict checks.
5. Order: build → gates → calibration and lock → study → record.

## To record at execution

Recorded under [outcomes](#outcomes) and the attempt directories.

Commands, source revision and local changes, binary/PTX/SPIR-V hashes, header and compiler versions, driver and loader, device and queue families, locked counts, realised orders and seeds, clocks, raw samples and checksums. Follow [workspace rules](../AGENTS.md) and [OSC policy](OSC.md), with bounded jobs within existing authorization.
