# What can stock Ascend falsify without a profiler?

**2026-12-29 · Method note from source review. Nothing here was run.** Critiques [E01](EXPERIMENT.md) and [E01a/b](BASELINE.md) and lists the limits of E02, a CUDA checkpoint-gap study.

**No cycle witness was qualified in this review.** E02 can show how a GL competitor perturbs CUDA progress. It is not a detector of simultaneous execution.

**Subsequent measurement:** [E02](PROGRESS.md) used one CUDA warp, not a grid-wide probe. The protocol there supersedes the illustrative thresholds and controls below. The recorded times did not follow the anticipated integer-µs lattice; the realtime GL shader clock was unavailable. The CUDA controls separated at 100 µs, but a gap occurred even after GL completion. Keep the distinction between checkpoint gaps and switches.

## E01: what it can and cannot decide

- **Positive verdict is out of reach on current access.** It needs attributed execution events or `L > 0` from pipe-cycle counters. [Counter probes failed](PROFILING.md), GPU Metrics needs elevated permission, and the named `gh100-ct` set is for a different chip than Ascend's A100.
- **Time-slicing verdict is also out of reach.** It needs the context-switch trace, which is system scope and held.
- **`L` is sound only with certified capacities, and is insensitive.** With all SMs as the bound for both sides, disjoint SM use can never give `L > 0`.
- **E01b's controls miss its failure mode.** Forced serial runs never have work queued on both sides, so they cannot show that preemption alone produces intersecting spans. Two CUDA processes without MPS, both fed, would test that: [MPS documents them as time-sliced](https://docs.nvidia.com/deploy/mps/latest/architecture.html), so intersecting spans there would be a demonstrated false positive.
- **E01a rejects one thing:** stock async speeding up this pair in this setup. A slower makespan does not separate alternation from contended co-execution, and per-SM occupancy was not measured.

## Clocks: no documented GL–CUDA timeline

| Source | What it gives | Limit |
| --- | --- | --- |
| `%globaltimer` ([PTX ISA 9.5 §10.28](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)) | 64-bit global ns timer, readable per CUDA thread | "Intended for use by NVIDIA tools"; target-specific, may change |
| `clock64()` ([CUDA 12.6.2 guide §7.13](https://docs.nvidia.com/cuda/archive/12.6.2/cuda-c-programming-guide/index.html#time-function)) | Per-SM cycle counter | Elapsed, not executing, cycles; includes time-slicing. Do not compare across SMs |
| GLSL `clockARB` ([ARB_shader_clock r5](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_shader_clock.txt)) | Local timing inside an invocation | Units undefined, need not be constant; uniform only within a subgroup |
| GLSL `clockRealtimeEXT` ([EXT_shader_realtime_clock r3](https://github.com/KhronosGroup/GLSL/blob/main/extensions/ext/GL_EXT_shader_realtime_clock.txt)) | Coherent across GPU invocations | Units undefined; no stated relation to CUDA; NVIDIA GL support unverified |
| GL timer queries, CUDA events | Elapsed time within one API | Include waits and preemption; separate domains |

An [NVIDIA staff post (2025-02-17)](https://forums.developer.nvidia.com/t/question-about-nsight-tools-timestamping-mechanism-and-clock-sources/323887/2) says one internal ns clock backs GPU timestamps, readable by CUDA and by graphics shaders "via various extensions". It also says pre-GH100 GPUs update it at **1 MHz**, raised to 31.25 MHz only while a tool runs. A100 is pre-GH100, so expect 1 µs steps unprofiled **[inference]**. A shared-clock GL stamp is a lead, not a contract: extension, units and offset would need qualification.

## Hardware events, Nsight, CUPTI

| Route | Status |
| --- | --- |
| Nsight Compute / GPU Metrics | [Failed in A03](PROFILING.md); cause not diagnosed. In-process CUPTI counter APIs were not probed and are not assumed to avoid counter permissions |
| Nsight GR context switches | System scope; held pending OSC guidance |
| [CUPTI compute-engine context-switch records](https://docs.nvidia.com/cupti/main/main.html) (§2.3.8, docs v2026.4.2) | Switch start/end with CUDA context ID; unsupported on MIG, vGPU, QNX. **Unverified:** CUDA 12.6 support, permission, whether graphics switches appear. The docs mention identifying contributing processes, so treat the scope question as the same as Nsight's until answered **[inference]**. Not probed |
| [CUPTI preemption records](https://docs.nvidia.com/cupti/api/structCUpti__ActivityPreemption.html) | CDP kernels only; not applicable |
| CUPTI/Nsight kernel and GL ranges | Spans; a preempted span can enclose other work |

## E02: CUDA checkpoint gaps under GL doses

Fixed dependent work per warp. Every `K` iterations, one lane stores (`%globaltimer`, [`%smid`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)) in its own preallocated slot. Read only after completion; check the recurrence output and record counts. Arms: CUDA solo; GL context idle; GL at several doses; paired CUDA without MPS; a second stream in the same context.

### Predictions, not proofs

- **Context alternation:** all live warps, on all sampled SMs, miss checkpoints over a common window while GL runs. Gap length should follow the GL busy burst for short bursts and level off near a time slice when GL stays fed.
- **Sharing within CUDA's residency:** some warps keep advancing; rates drop or only some SMs gap.

For scale only: the unreviewed preprint [Berth v1 §2, Table 1](https://arxiv.org/pdf/2611.25091) reports about 2 ms default slices, about 0.2 ms switch cost and switching on idle, between **two CUDA processes** on A100 PCIe 40 GB, driver 580.178.04. None of this is established for GL or OSC.

| Statement under test | E02 can |
| --- | --- |
| "This GL dose leaves CUDA progress unchanged" | Reject it, with a dose-dependent change outside the solo-repeat envelope |
| "The sampled CUDA warp always reaches a checkpoint within the solo envelope" | Reject it with a longer interval; not a claim about unsampled work or the precise time of GL execution |
| "CUDA and GL strictly alternate on the whole GPU" | At most raise an anomaly: GL completed inside the kernel window with no all-warp gap. Escalate to a qualified witness |
| "CUDA and GL execute simultaneously" | Neither confirm nor reject |

### Caveats to carry into the result

1. **Timer.** Keep tools off (they change the update rate). Log the smallest nonzero step and check monotonicity per warp; cross-SM coherence is an assumption. Make checkpoint spacing far above 1 µs and the gap threshold far above spacing but below a slice (starting proposal: 20 µs and 200 µs). Fix the threshold from solo runs before viewing GL arms.
2. **Probe effect and code motion.** Use volatile inline PTX, inspect the emitted code, and compare solo duration with and without checkpoints. No shared atomics or host traffic during the run.
3. **What a gap means.** Only "this warp recorded no progress". Warp scheduling, memory or cache contention, clock changes and other clients can also stretch intervals. Slowdown without gaps does not show co-execution.
4. **Live warps.** Do not infer residency from grid size. Use each warp's first and last records to decide who was live; report SM coverage. Warps not yet started or already finished are not stalled. Count context-wide gaps only as the common intersection over live warps; report partial gaps separately.
5. **`%smid`.** The PTX manual says it can change on rescheduling after preemption. A change is not attribution to GL; no change does not exclude preemption.
6. **Was GL there?** Never subtract GL time from `%globaltimer`. Bracket globaltimer against the host clock with small kernels before and after, keeping the launch-to-sync uncertainty. Record host GL submit and fence-completion times, and check the CUDA end event is still incomplete at fence completion. This bounds when GL ran; it does not say GL ran throughout. Verify GL pixels afterwards. No mid-draw polling: even coherent mappings [guarantee server writes to the CPU only after a sync](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_buffer_storage.txt), and no spin handshake.
7. **Paired CUDA calibrates sensitivity, not GL.** Both kernels share one timer, so their progress windows can be compared directly; confirm no MPS server. Graphics–compute switching may differ in granularity and cost. The same-context stream is not a guaranteed concurrent control; report what it did.
8. **Dose.** Vary burst length and duty cycle separately. GL solo timer duration labels a dose; it is not a lower bound on exclusive GPU demand, so do not subtract gap totals from it to claim overlap.
9. **Scope.** Randomize arm order across process restarts and keep every run. Record clock policy and our own configuration only; do not inspect other clients on shared nodes. A result applies to this pair, driver and GPU, not to RLinf.

## Open gaps

- Effective timer step and cross-SM coherence on Ascend A100.
- Graphics-to-compute switch granularity and slice behaviour on driver 580.95.05.
- Whether CUPTI switch records are permitted, job-scoped or graphics-aware.
- An authorized execution-level witness. E02 does not replace it.
