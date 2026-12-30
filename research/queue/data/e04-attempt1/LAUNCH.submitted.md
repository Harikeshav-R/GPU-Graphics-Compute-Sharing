# E04 — does the compression seen with Vulkan-launched PTX survive a native CUDA launch?

**2026-12-29 · Preregistered before implementation was complete and before collection; amended the same day, still before collection (conditioning processes, clock records, outcome classes, caveats). No trials collected.** Base revision `e6359bc`; local changes: [E03](QUEUE.md), this record and `research/queue/`. One bounded job within existing authorization and [OSC policy](OSC.md).

## Why

[E03](QUEUE.md#outcomes) is Inconclusive solely because calibration drift left the solo ratio at about 2.15. Its exploratory dual times were close to graphics alone. E04 does not rescue or re-analyze that verdict. It asks whether the same graphics chain and PTX behave differently when the PTX is launched through the CUDA driver API.

## Arms

| Backend | Command | PTX launch |
| --- | --- | --- |
| embedded | `./host 1048576 1048576` | `vkCmdCudaLaunchKernelNV` on the compute-only queue (E03 path, unchanged) |
| native | `./host 1048576 1048576 --native` | [`cuLaunchKernel`](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html) on an explicit nonblocking stream in the UUID-matched device's primary context |

Same binary, same `kernel.ptx`, same parameters and output oracle, same Vulkan device, queues and graphics work. Native output is mapped pinned host memory ([`cuMemHostAlloc`](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) with `DEVICEMAP`, not write-combined; embedded: a host-coherent Vulkan buffer), with no CUDA copies. In both, the CPU poisons it before timing and reads it after completion; native also calls `cuStreamSynchronize` after the end timestamp for host visibility. It polls the stream and the graphics fence in one loop with a 2 s limit and adds no implicit synchronization at submission; embedded waits with `vkWaitForFences`. A serial arm fully completes its first side before submitting the second; a dual arm makes both submissions before any wait. `CUDA_LAUNCH_BLOCKING` is unset. Embedded mode creates no CUDA context and loads no native module. The graphics side is Vulkan in both backends; **neither is OpenGL**.

## Schedule

- **Conditioning, before pair 0:** one fresh process per backend, embedded then native. Each runs E03's eight control checks (two seeds × round counts 16 and 1024, each side alone), then two full blocks, blocks 0–1 of the pair-0 schedule, at the fixed counts. It is validated (device gates, exact outputs, wrong-seed rejection) and retained; its timings are excluded and not gated. A failure makes the study Inconclusive.
- Five pairs `r` = 0–4, each two fresh processes. Embedded runs first for even `r`, native first for odd `r`.
- Both processes of a pair use the identical E03 schedule and seeds for restart `r`: 12 blocks of the six arms `gfx`, `ptx`, `gp`, `pg`, `dual_gp`, `dual_pg`; blocks 0–1 warm-up, 2–11 measured.
- Both round counts are fixed at 2^20. No pilot, calibration or retuning, and no control rows in pair processes.
- Record SM clock and related `nvidia-smi` fields before and after every process.
- Retain every row and log, including partial output. No replacement trials, outlier removal or automatic retry.
- The job wrapper stops the whole run after 240 s; a cut-off run is incomplete, hence Inconclusive.

Measurement is E03's: host monotonic clock from before the first submission to completion of all the arm's work. Dual skew runs from entry of the first submission to return of the second, including the `cuLaunchKernel` return where that is the call.

## Validity

Every pair must pass all of:

1. E03's device, feature and queue gates in every process.
2. Every output exact on every trial, conditioning and warm-ups included; in every process each side rejects the wrong seed.
3. In every process: `G` and `P` solo medians each within 5–25 ms with `max/min ≤ 2`; `gp` and `pg` each within 10% of `G+P`; every measured dual trial has skew below 10% of `min(G,P)`.
4. Across the two backends of the pair, for `gfx` and for `ptx` separately: larger solo median over smaller at most 1.10.
5. Complete data in the preregistered order.

## Preregistered verdict

Per pair process, over the 10 measured blocks, take each arm's median. Let `Σ = G + P`, `D` range over `dual_gp` and `dual_pg`, and `S` over `gp` and `pg`, all from that process. A process **compresses** if `max(D) ≤ 0.8·min(S)` and `max(D) ≤ 0.8·Σ`. It is **near serial or worse** if `min(D) ≥ 0.95·max(S)` and `min(D) ≥ 0.95·Σ`, so both orders take about serial time or longer.

Take the first outcome that applies, over all five pairs:

| Outcome | Condition |
| --- | --- |
| **Inconclusive** | any validity condition fails, or data are missing or invalid |
| **Candidate launch-path contrast** | every embedded process compresses and every native process is near serial or worse |
| **Both compress** | every process of both backends compresses |
| **Embedded not replicated** | no embedded process compresses; report native separately |
| **Native intermediate** | every embedded process compresses; no native process compresses or is near serial or worse |
| **Mixed** | anything else: pairs fall in different classes |

Every outcome other than the first two is no launch-path contrast. The 1.10 cross-backend gate applies to `gfx` and `ptx` solo medians only, not to serial or dual arms. Report every per-process median, ratio and skew; do not pool pairs. These are decision thresholds, not confidence bounds.

## Tradeoffs and limits

- **Fixed counts are informed by E03.** They avoid repeating calibration drift. [Inference] PTX at 2^20 should take about twice its E03 time, near graphics; if solo times fall outside the gates, the result is Inconclusive.
- **Clocks are not controlled.** E03's pilot started at 210 MHz. Conditioning, two warm-up blocks, alternating order and the cross-backend gate limit ramp effects; endpoint clock records do not show clocks during a trial.
- **The 1.10 cross-backend gate is strict.** A real difference in solo kernel speed between the two loaders would make the run Inconclusive.
- **A blocking native launch reads as invalid.** If a launch call waits on other work, the skew gate fails; that is reported, not counted as serial-like.
- **A contrast is not queue causation.** The main confound is a separate CUDA context (and channel group, [Inference]) versus one `VkDevice`. Near-serial native timing is what time slicing between contexts would produce [Inference], but does not prove it. MPS is not tested and whether it is active is unknown: only the presence of its variables in the job's own environment is recorded (with other launch-relevant variables). No system or process scans are made.
- **Identical PTX is not identical machine code.** The driver compiles each path; `kernel.sass` comes from offline `ptxas`, not from either runtime. The solo gate only bounds speed differences. Output allocation (CUDA or Vulkan) and completion also differ.
- **Serial arms may exceed `Σ`** within the 10% gate, for example from context switching. This can push a serialized native result below 0.95 into intermediate; the threshold stays conservative.
- **Strongest permitted wording** for a candidate: on this stack, this fixed two-chain job finished materially sooner than serialized with embedded PTX launch, and did not with a CUDA-driver context plus Vulkan. "Native" here is CUDA plus Vulkan, not the CUDA plus OpenGL target.
- **No concurrency proof.** Compression does not establish simultaneous instruction issue or SM co-residency, and serial-like timing does not establish time slicing. E03's other [limits](QUEUE.md#what-a-result-would-and-would-not-show) apply.

## To record at execution

Submitted source snapshot and this record with checksums, commands, binary/PTX/SPIR-V hashes, environment, backend log lines, `provenance.json`, `status.json`, `summary.json`, raw CSVs and logs as `<OUTDIR>/<backend>/conditioning.{csv,stderr}` and `<OUTDIR>/<backend>/restart0..4.{csv,stderr}`, and an independent check. Planned interface from `research/queue/`: `python3 compare.py run OUTDIR`, then `python3 compare.py analyze OUTDIR`.
