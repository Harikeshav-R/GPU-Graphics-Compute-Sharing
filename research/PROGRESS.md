# E02 — does OpenGL interrupt progress inside a CUDA kernel?

**Measured on one Ascend A100 · 2026-12-29.** The CUDA chain reached checkpoints roughly every 10 µs alone. With the same 1,024 GL draws but increasing shader work, it had **1, 3, then 9 gaps ≥100 µs** in every measured trial. All five restarts passed both the interruption and calibration criteria. This supports coarse interruption over uninterrupted progress. **It does not establish a switch count, exclusive alternation or simultaneous GL/CUDA execution.** The same GPU rejected both prerequisites for the documented Vulkan CIG path.

## Observations

Milliseconds, median of five restart medians, ten measured trials per arm per restart. Gap count and sum refer to the primary CUDA chain. Host time includes launch staggering, IPC and waits, not validation. GL time spans the whole batch; it is not a measure of active rendering.

| Arm | Host | GL timer | CUDA events | CUDA sample span | Gaps | Gap sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA solo | 80.931 | — | 80.898 | 80.892 | 0 | 0 |
| GL solo | 14.361 | 14.126 | — | — | — | — |
| GL then CUDA | 95.587 | 14.126 | 80.898 | 80.892 | 0 | 0 |
| CUDA then GL | 95.451 | 14.126 | 80.898 | 80.892 | 0 | 0 |
| Async low | 81.322 | 0.044 | 81.289 | 81.282 | 1 | 0.400 |
| Async mid | 85.478 | 8.378 | 85.445 | 85.438 | 3 | 4.575 |
| Async high | 97.947 | 30.971 | 97.915 | 97.907 | 9 | 17.101 |
| Two CUDA processes | 174.781 | — | 170.763 | 170.756 | 37 | 90.217 |
| Two CUDA streams | 83.995 | — | 80.898 | 80.892 | 0 | 0 |

- **Control that E01 lacked:** separate CUDA processes had **166.396 ms** of intersecting sample spans, yet **0/83,153** full 100 µs bins had a post-initial checkpoint from both chains across the 50 measured pairs. For independent streams, **77.828 ms** intersected and **38,850/38,850** bins had both. No pair lacked full bins. This is an observed counterexample to inferring sustained joint progress from overlapping spans. The stream pair sampled different SM IDs; the processes sampled the same ID. No within-chain ID change was seen. Neither fact certifies simultaneous issue or a particular scheduler.
- **Dose:** high gap sums by restart: 17.1001, 17.1012, 17.1096, 17.1089, 17.1002 ms. High minus solo sample span ranged from 17.014 to 17.024 ms across restart medians. Ordinary median spacing was 9.888 µs across arms; summed gaps include normal work and can exceed the extra span. At 25 µs the counts were unchanged; at 500 µs low/mid/high had 0/3/8. The ranking survived. Solo and both forced orders had no interval above 9.888 µs in measured trials. The first warm-up block included a slower solo chain (~95 ms); no outlier removal.
- **Clock checks:** smallest measured spacing 9.824 µs. Relative times were multiples of 32 ns, not simply integer µs as one might expect from the [staff-post lead](DISCRIMINATOR.md). Neither this lattice nor minimum spacing establishes clock accuracy. Measured primary event durations exceeded sample spans by 5.38–16.10 µs. All 150 measured async GL trials passed the nominal host bracket below.
- **Correctness:** 540 trial rows, including 90 warm-ups. All 360 GL batches (2,880 targets; 188,743,680 pixel values) and 600 CUDA chains (4,915,800 checkpoint states plus 19,200 final lane states) passed the workers' checks before the corresponding CSV row was emitted. The CSV retains times and SM IDs, not pixels or numerical states. Independent reduction from the CSV reproduced the dose ordering, bin contrast and seeded schedule; it cannot revalidate discarded outputs.

### Post hoc challenge: not all nine gaps can be assigned to the draw

Under the host-bracket assumptions below, in **50/50 high trials** seven gaps ended before the host received GL completion, the eighth straddled it and the ninth began **at least 2.195 ms after** receipt. The last gap was only 0.341–0.349 ms wide. Low and mid ended with a straddling gap, none later. This falsifies the simple reading “one gap = one interval of drawing” under the clock assumption. The GL fence had already signaled. Driver housekeeping, another scheduling event or an unrelated stall remain possible. The high arm's intervening runs of CUDA checkpoints were quite regular (2.074–2.084 ms from previous gap end to next gap start). No causal label follows from periodicity.

To reproduce this **exploratory** classification from each measured async row, use `t0` as relative ns. For each gap `[x,y]` with `y−x ≥ 100000`, the possible host-time offset is `[0,C−D]`. Count `y+C−D < G` as before, `x > G` as after, `x+C−D < G < y` as straddling, everything else ambiguous. The minimum `x−G` among after gaps is 2,195,390 ns. This uses receipt as an upper bound on GL completion, not a GPU draw timestamp. Keep all nine in the original statistic.

The first gap's left endpoint in all 150 measured async GL trials was 4,196,608–4,196,640 ns after the initial sample, despite release delays of 3,027,072–3,064,994 ns. The median from one gap's right endpoint to the next left endpoint was **2,073,984 ns** in both the GL arms pooled (500 intervals) and separate CUDA processes (1,800). This is consistent with a common scheduling cadence. The narrow release range cannot distinguish a fixed schedule from a synchronized launch path. A phase sweep would test that distinction, not establish simultaneous execution.

**Interpretation and next decision.** A lightly loaded CUDA warp still showed long, regular interruptions in association with GL work, not merely a smooth reduction in rate. The separate-process calibration, dose response and elapsed-time cost favor time slicing over uninterrupted sharing. A stalled warp during genuinely concurrent work, partial overlap, or faster alternation could also fit. We have no GL progress samples in those bins, no elapsed-to-active conversion, no certified cross-clock error and no system-scope events. Even matching the solo GL duration would not identify lost CUDA work. The result cannot establish how E01's different kernel ran. Do not pursue native GL integration on the assumption that host colocation or spare SMs suffice.

### Mechanism gate

[Reduced probe output](progress/gates.txt) on the UUID-matched device: CUDA `CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED` successfully returned **false** and Vulkan 1.4.312 did **not** enumerate `VK_NV_external_compute_queue`. Stop before external-queue creation. This rejects the documented [Zink + CIG route](VUDA.md) here, not on all Linux drivers. `VK_NV_cuda_kernel_launch`, `VK_KHR_shader_clock`, external-memory and semaphore FD extensions were listed; feature bits, dispatch, interoperability and overlap were not tested. Recording PTX in a Vulkan command buffer would be a [different control](SUPPORT.md), not transparent scheduling of native CUDA streams.

GL advertised `GL_ARB_shader_clock` and `GL_NV_shader_thread_group`, and minimal compute shaders using them compiled. `GL_EXT_shader_realtime_clock` was absent and its shader failed compilation with `C0202` (extension not supported) and `C1503` (undefined `clockRealtime2x32EXT`). No shader was run by this probe. The local clock is not a common CUDA–GL timeline. Prefer a two-sided native-GL progress study with explicit clock qualification or authorized scoped execution events over repeating endpoint traces. Treat any translated backend separately and recheck both gates on any new device.

## Protocol fixed before collection · 2026-12-29

[Baseline E01](BASELINE.md) left a serial explanation: pause an in-flight kernel, draw, resume. Changing process topology alone would not address that ambiguity. [Discriminator review](DISCRIMINATOR.md) describes instrument limits. Instead of assuming a preempted interval was productive, test a narrower prediction: **if rendering causes coarse interruptions, long intervals between fixed CUDA checkpoints should occupy more time as GL work increases.** A smooth slowdown need not have this signature. This is a new diagnostic pair, not a remeasurement of E01 throughput or a mechanism comparison.

- **Primary statistic:** for one chain, sum the **full** widths of consecutive checkpoint intervals ≥100 µs, including the ordinary work inside each. Also report counts, maxima, SM changes, total span, and sensitivity at 25/500 µs. No gap is automatically a preemption. No assumed GL/CUDA epoch. Thresholds fixed independently of data, not the illustrative spacing in the review.
- **Decision:** look for strictly ordered median gap sums `high > mid > low` in every restart, `high` above both forced orders and CUDA solo in each, and a median ordinary solo spacing below 25 µs. Otherwise the specified signature failed. Equal gap sums, little useful overlap opportunity, or unqualified controls cannot establish sharing. Compare restart medians, not independent checkpoints; descriptive, not population inference.
- **Calibration:** same pair of CUDA chains in one process on independent streams versus separate processes without MPS. In full 100 µs bins inside both spans, count bins containing a post-initial checkpoint from each, not merely active spans. Require at least one full bin per measured CUDA pair and, per restart, median shared fraction >0.8 for streams and <0.2 for processes to interpret the contrast. These are empirical scale controls; even a shared bin admits rapid serial alternation. Check CUDA MPS device attribute, not other users' processes. No system traces, profiler or monitoring changes.
- **Coverage diagnostic:** in GL async trials let `D` be the CUDA checkpoint span, `C,G` times from first release to each DONE receipt, `d` time just before GL release. If both clocks measure ns at the same rate, the first CUDA sample occurred in `[0,C−D]` and the last no earlier than `D`. Count `C−D+100 µs ≤ d` and `G+100 µs ≤ D` together. This puts the GL host bracket inside the sampled span under that assumption; the margin is not a certified error bound. Keep all batches. Even successful containment does not align individual samples or prove any execution within a gap.

## Implementation

[Driver](progress/run.py) keeps one [unchanged GL worker](baseline/gl.cpp) and two [CUDA workers](progress/probe.cu) alive for a restart. Inactive workers wait on pipes. Five fresh restarts × 12 blocks × nine arms, `random.Random(42).sample` without replacement per block; blocks 0–1 warm up. Trial number starting at 1 times eight is the seed (GL first frame); peer seed +1. Every active worker arms before release. Validate only after all device completions, before reuse. Timeouts or incorrect outputs invalidate a success claim.

| Arm | Work |
| --- | --- |
| `solo`, `gl` | CUDA or long GL alone |
| `gc`, `cg` | Long GL and CUDA, releasing second only after first DONE, both orders |
| `low`, `mid`, `high` | CUDA first, wait 3 ms on host, release GL without awaiting CUDA. Same 8 × 128 two-row draws, 1 / 12,325 / 49,300 rounds per pixel |
| `process`, `streams` | CUDA then identical CUDA peer after 3 ms host sleep, via parent pipe or second in-process stream respectively. Different launch paths, not a pure measure of process overhead |

GL uses the E01 `R32UI` 256² targets, batch timestamps, fence, flush and exact all-pixel oracle including swapped-ID rejection. CUDA uses one block of 32 lanes, 8,192 segments of 512 dependent `mad.lo.u32` steps with the E01 constants and initial value `lane XOR (seed × 0x9e3779b9) XOR 0x50520001`. Lane 0 stores initial and segment states, [PTX `%globaltimer` and `%smid`](https://docs.nvidia.com/cuda/archive/12.6.2/parallel-thread-execution/index.html); check all states and all 32 final lanes via CPU binary powering. No live read of GPU data. Check the emitted machine loop. The small CUDA grid deliberately leaves space; results do not transfer to E01's grid. Instrumented and uninstrumented jobs are not compared.

Separate [capability gate](progress/capabilities.cpp): check the [CUDA attribute](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__TYPES.html) and [Vulkan device extension](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_external_compute_queue.html) on the same physical GPU. Require both before investing in a Vulkan CIG handoff; even both would not establish co-execution or a native GL path. Check shader clock/SM extensions separately. No Vulkan logical device or undocumented intervention.

## Provenance and reproduction

Base `52d8466764e8976f604852b28030f981789566c4`, plus local E02 files and concurrent research-note updates. [Hashes](progress/SHA256SUMS) cover all new code and retained evidence. The staged preflight and baseline inputs matched the [A02](PREFLIGHT.md) and [E01](baseline/SHA256SUMS) hashes. Generated `identity.inc` matched E01. [Machine loop](progress/chain.sass) is the `cuobjdump -sass` instruction listing through `EXIT` without encodings: dependent `IMAD R9,R9` inside the 512-step loop, timer and virtual SM reads and three stores inside the outer loop. It establishes instruction placement, not uninterrupted execution. Built probe SHA-256 `d1d0fe485515a8835be254e75f2de438567f254d70ccb5620fadad43dda6939d`, capabilities `91d5de34b6060b8f86184fe333a6569fe2b1e8a532e0417a3d7eb366a9d903ea`, GL `7b660181156479a379f93c6a31f54c49076460c44bec6efd694febe94fe2901b`.

Ascend, Linux `5.14.0-570.154.1.el9_6.x86_64`, NVIDIA A100-PCIE-40GB (40,960 MiB), compute capability 8.0, default compute mode, MIG disabled, MPS device attribute false, driver 580.95.05, runtime/driver API 12.6/13.0, EGL 1.5, NVIDIA desktop GL 4.6. Slurm and CUDA numeric tokens differed; sole CUDA device matched NVML, one of four EGL handles, the live GL context and one Vulkan physical device by UUID. A02 passed again. No clock or monitoring changes, affinity tuning, exclusive-node assumption, profiler, `vis` or external support contact.

Rechecked [OSC rules](OSC.md), own association and jobs, partition and shape before submission. Slurm 26.05.6 `debug-nextgen`, one node, four CPUs, 16,108 M, `billing=4`, one A100. Submitted 22:54:07 UTC; in-task 22:55:25–22:56:24; accounting **COMPLETED 0:0**, 60 s elapsed, limit 5 min. Login build used g++ 11.5.0, nvcc V12.6.77 and, only for the driver-API capability probe, CUDA 12.9.1 headers/stubs (V12.9.86 module) and system Vulkan headers revision 304. Compute Python 3.9.21, local analysis Python 3.15.3 on macOS arm64.

Stage fresh private sibling directories `preflight` (`cuda.cu`, `egl.cpp`, `run.sh`), `baseline` (`build.sh`, `gl.cpp`, `compute.cu`, `worker.hpp`, `pair.py`) and `progress` (new sources/scripts only). From `progress`, [build](progress/build.sh) in a login shell and [submit](progress/run.sh) in a fresh shell. Effective commands; job ID and raw logs were private:

```bash
umask 077
bash build.sh
# Fresh shell
umask 077
opts=(--account="${ACCOUNT:?authorized project}" --partition=debug-nextgen --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --time=00:05:00 --job-name=e02-progress)
sinfo -h -p debug-nextgen -o '%P %a %l'
sbatch --test-only "${opts[@]}" --wrap=true
srun "${opts[@]}" --immediate=180 bash -c 'printf "%s\n" "$SLURM_JOB_ID" > jobid; exec bash run.sh' </dev/null >job.log 2>&1
sacct -X -j "$(<jobid)" -P -o State,Elapsed,ExitCode,AllocTRES,ReqTRES,Timelimit,Partition
```

[Compressed CSV](progress/samples.csv.gz) copied from staged `baseline/` with SHA-256 verified. It retains realized order, seeds, relative times only and virtual SM numbers. `t0,sm0` are primary, `t1,sm1` peer, space-separated, relative to earliest CUDA sample in the trial for times only. Absent series empty; inactive durations zero. `peer_ns` exists only for the process peer. `delay_ns` measures pipe-release separation for async processes, not actual device lag. `c_done_ns` includes both completions for streams. Private staging and identifying logs removed. Reproduce the scored summary from local `research/progress/`:

```bash
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest test_analyze
python3 -B analyze.py samples.csv.gz
```

[Analyzer](progress/analyze.py) checks exact trial coverage, series, timing fields and thresholds. [Tests](progress/test_analyze.py) include nested spans with alternating progress, missing coverage, boundary cases, truncated evidence and invalid samples.
