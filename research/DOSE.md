# E10 — fixed-work shared-memory reservation, two jobs

**Preregistration, written 2026-12-30T04:20Z, before any E10 collection; no E10 GPU run has occurred.** Base revision `8c9ec7d`. After the first job is submitted, design, thresholds and labels do not change. Follows [E09c](PRESSURE.md#e09c-preregistration), whose records and frozen sources stay unchanged. E10 data are not pooled with E09b or E09c.

## Question, hypothesis, falsifiers

Does a 49152-byte dynamic shared-memory request per PTX block shorten end-to-end dual time (`ready_ns`) by at least 10% at fixed work, and is any reduction specific to dual execution rather than a change in standalone or serial speed?

Motivation, exploratory only: E09c was Inconclusive in both widths because its solo-balance eligibility failed. Its width-256 ready-time ratios (49152 / 0) were 0.817–0.845 ([outcome](PRESSURE.md#e09c-outcome)). Width 256 and the 49152 dose were chosen with that knowledge. E10 is fresh data.

| Claim | What would count against it |
| --- | --- |
| Material reduction | Any restart in either job with a ratio above 0.90 (all above 0.90 in both jobs: Not material; otherwise Mixed). |
| Dual-specific | Any restart where a serial (`gp`, `pg`) or solo PTX ratio is within 0.05 of the larger dual ratio, or lower. |
| Occupancy proxy | Probe control depth below 5 or 49152 depth above 3 in any cycle of either job. |

## Approaches

- **Chosen:** paired 0-versus-dose rows at E09c's locked work, with no absolute solo-time target; dual, serial and solo arms under the same pairing; two separately submitted jobs; a separate instrumented probe after timing.
- **Rejected:** another E09b-style run with a fresh pilot (its eligibility gate depends on solo times hitting a target, which E09c missed); selecting the best dose from the results; instrumenting the timed kernel (it would change what is timed).
- **Not run:** a native CUDA/OpenGL mechanism probe ([below](#native-cudaopengl-decision)).

## Workload and schedule

Implementation: [`dose/build.sh`](dose/build.sh), [`dose/run.py`](dose/run.py), [`dose/job.sh`](dose/job.sh), [`dose/analyze.py`](dose/analyze.py), reusing the [pressure harness](pressure/run.py) protocol, including its output replay and wrong-seed controls.

- Fixed work in every timed row, conditioning included: width 256, path `deferred`, 59155 graphics rounds, 1024 blocks × 256 threads, 38568 PTX rounds (E09c's locked values). No pilot or recalibration.
- Hardware, identity and compute-only queue checks as in E09b. `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK` must equal 49152 before any trial. 48 KB is the per-block limit without opt-in ([CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)); the value is passed as `sharedMemBytes`, the dynamic shared memory per block ([Vulkan reference](https://docs.vulkan.org/refpages/latest/refpages/source/VkCudaLaunchInfoNV.html)). The kernel never touches it.
- Jobs A then B: one GPU, 5-minute debug allocation each, 240 s run backstop. They are not claimed to use distinct devices. Each runs restarts 0–3 (fresh processes; technical repeats, not independent samples), then one probe process. One attempt, no retries, no outcome-driven stopping. An infrastructure or correctness failure in the timed processes ends the run, and B is not submitted after such a failure in A. A probe failure is recorded and does not veto timing.
- Restart RNG: `random.Random(10000 + 100*job + restart)`, job A = 0, B = 1. Each restart opens with 24 excluded `dual_gp` conditioning rows alternating 0 and 49152, then cycles 0–9 (0–1 warm-up, 2–9 measured).
- Each cycle shuffles 18 adjacent pairs: three contrasts (24576, 40960, 49152, each against its own fresh 0) × six arms (`gfx`, `ptx`, `gp`, `pg`, `dual_gp`, `dual_pg`). Both rows of a pair share the input seed. Per arm and contrast, the 8 measured pairs are randomized with 4 treatment-first and 4 control-first. 384 rows per restart. No row is dropped as an outlier.
- Retained per job: schedule and seeds, raw CSVs, stderr, host send/receive times, provenance, hashes, and clock snapshots before and after.

## Primary rules

Metric: within-pair `ready_ns` ratio, dose / 0. Medians are over the 8 measured pairs of one job and restart (mean of the middle two), unrounded. Restarts and jobs are never pooled. Comparisons are inclusive unless written strict.

**Restart statistic:** the median 49152 / 0 ratio of `dual_gp` and of `dual_pg`; take the larger (worse).

**Validity gates, every restart:**

1. **Skew:** for each dose (0, 49152) and dual order, at least 7 of 8 rows of the 49152 contrast satisfy `10 × skew_ns <` the smaller of the `gfx` and `ptx` median `elapsed_ns` of the same restart, contrast and dose (strict).
2. **Placebo:** the median 49152 / 0 ratio of the `gfx` arm, which launches no PTX, lies in [0.90, 1.10].
3. **Order effect:** for each dual order, |median ratio of the 4 treatment-first pairs − median of the 4 control-first pairs| ≤ 0.10.

**Global gates, every job:** run complete; required and unchanged hashes; per-file SHA-256; MIG disabled in clock snapshots; stderr gates (UUID match, `cuda_shared_per_block=49152`, compute-only queue, wrong-seed rejection per side); exact schedule, seeds and row shape; every retained output word replayed on the CPU.

**Job label:**

| Label | Condition |
| --- | --- |
| Inconclusive | any validity or global gate fails (values are still reported) |
| Material | restart statistic ≤ 0.90 in all 4 restarts |
| Not material | restart statistic > 0.90 in all 4 restarts |
| Mixed | otherwise |

**Combined:** Inconclusive if either job is; else the shared label if A and B agree; else Mixed.

**Dual-specific**, only for a Material combined result: in every restart of both jobs, `max(dual_gp, dual_pg)` ratio ≤ `min(gp, pg, ptx)` ratio − 0.05, all at the 49152 contrast. Otherwise the reduction is not attributed to dual execution.

## Exploratory (no decision)

Absolute `ready_ns` and `elapsed_ns`; `elapsed_ns` ratios; solo, serial and dual-versus-serial values; every contrast × arm, including 24576 and 40960; each treatment order; first versus last four measured cycles; placebo at other contrasts. No significance tests, dose selection or monotonicity requirement.

## Occupancy proxy probe

Separate solo PTX process after all timing, separately instrumented PTX, same useful work and output checks. RNG `random.Random(10000 + 100*job + 4)`; 4 cycles over doses [0, 49152, 24576, 40960], rotated left by the cycle number, one input seed per cycle. In each block, lane 0 brackets the recurrence with volatile SM id and `globaltimer` reads and records `%dynamic_smem_size`. One row per block: `trial,block,bytes,sm0,sm1,t0,t1`.

Per launch: for each observed SM, the maximum depth of the half-open intervals [`t0`, `t1`) (ends processed before starts at ties); then the median across SMs.

| Status | Condition (both jobs, all cycles) |
| --- | --- |
| Inconclusive | missing or invalid records, wrong output, incomplete coverage, `bytes` ≠ requested, `sm0 ≠ sm1`, `t1 ≤ t0`, fewer than 90 SMs observed, or build/run failure |
| Supported | valid, and every dose-0 launch has median depth ≥ 5 and every 49152 launch ≤ 3 |
| Unsupported | valid, otherwise |

24576 and 40960 depths are reported only. The thresholds come from limits for compute capability 8.0: 2048 resident threads per SM (8 blocks of 256) and 164 KB shared memory per SM (at most 3 blocks of 48 KiB) ([Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)). [Inference] Registers, the driver's shared-memory carveout or scheduling may lower the depth actually reached.

## Interpretation limits

- A timing result is an elapsed-time effect of the request on this PTX workload through `VK_NV_cuda_kernel_launch`. It does not show simultaneous instruction issue, SM co-residency with graphics, partitioning, or a cause. Clocks and power (unlocked, sampled only around processes), cache and L1/shared carveout changes, wave or tail effects from fewer resident blocks, and host submission effects remain alternatives.
- The probe is a proxy. `%smid` is a momentary location that can change under preemption, and `%globaltimer` is documented as intended for NVIDIA tools with target-specific behaviour ([PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)). Equal endpoint SM ids do not exclude migration in between. Intervals cover lane 0's recurrence, not block residency. The probe runs solo, uses a different binary from the timed kernel, and says nothing about graphics occupancy or dual rows. It is not an occupancy proof.
- One GPU model and driver, two jobs, technical restarts, thresholds used as decision rules rather than confidence bounds. Not LIBERO, PyTorch, the CUDA runtime, OpenGL or RLinf.

## Steps

1. Implement `dose/`; run local tests (missing pair, wrong output, threshold edges, carryover, interval ties, allocation mismatch).
2. Independent review of this record and the implementation; corrections before submission are listed under Amendments.
3. Build, record source and binary hashes, submit A; after it completes without infrastructure failure, submit B.
4. Analyze with `analyze.py`, reproduce independently from raw files, review, then record outcomes in a separate `DOSE-RESULTS.md` and update status.

## Native CUDA/OpenGL decision

No native-mechanism experiment is added to E10. The design check of 2026-12-29 found no documented, unprivileged setting that makes CUDA and OpenGL contexts eligible to co-run, so there is nothing to toggle ([support record](SUPPORT.md); [MPS architecture](https://docs.nvidia.com/deploy/mps/latest/architecture.html) has no graphics text, and silence is not proof). The documented CUDA co-scheduling route takes its shared data from Direct3D 12 or Vulkan, not OpenGL ([`cuCtxCreate`](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html), [external compute queue](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_external_compute_queue.html)). The next safe step on that path is a query-only capability gate on suitable hardware once access exists; even a pass concerns Vulkan, not native NVIDIA OpenGL. A documented OpenGL handoff would reopen this decision.

## Amendments

2026-12-30T04:25Z, before any collection; checked against `run.py`, `analyze.py`, `job.sh`, `build.sh` and `host.patch`. No threshold changes.

- **Freeze.** This file is frozen at the first submission. Outcomes and later corrections go in a separate `DOSE-RESULTS.md`, so that this file keeps matching any recorded manifest or hash.
- **Combined result** comes only from `python3 -B research/dose/analyze.py OUTA OUTB`, which re-analyzes both jobs. It requires jobs A and B in that order, identical timing hashes, and one GPU model name and driver version, which must also agree across each job's clock snapshots. It does not require the same physical device. Otherwise the verdict is Inconclusive and the probe inconclusive. Probe-only files are `probe`, `probe.ptx`, `probe.cu`, `probe.hpp`, `probe_ptx.gen.cpp` and the probe's `cubin`, SASS and build log; every other hashed file, including `build.sh` and `host.gen.cpp`, is a timing file. A probe-only hash difference makes the combined probe inconclusive and leaves the timing verdict unaffected. The combined probe is Supported only if both jobs are, and inconclusive if either is.
- **Probe gates.** The PTX-only probe runs no graphics side, so it requires only the PTX wrong-seed rejection. A launch observed on fewer than 90 SMs makes the probe inconclusive.
- **SASS check.** `build.sh` heuristically checks, in `cuobjdump` output of an offline `ptxas` compile, that the recurrence multiply lies between the first and last `globaltimer` reads. It does not verify the code the driver JIT-compiles from `probe.ptx` at run time.
- **Mandatory offline provenance verification.** `analyze.py` checks only that required hashes are present, well formed and equal between jobs. Before any outcome is accepted, an independent reducer or operator must compare, for each job, the actual source archive's contents with its `manifest.sha256`, and the staged source and built files with `build.sha256` and `provenance.json`; all shared entries must agree. A missing item or mismatch in a timing file makes the timing result Inconclusive; in a probe-only file it makes only the probe inconclusive.
- **Analyzer freeze.** `analyze.py` is not among the staged job files; its SHA-256 is recorded before A is submitted, and the reported analysis uses that file.
