# E01a/b — stock two-process CUDA + desktop OpenGL

**2026-12-29 · Baseline measured; spatial co-execution unresolved.** On Ascend, independent submission finished **10.6% later** than the average of the two forced orders for long batches (paired median across five restarts). All checked outputs matched. In a separate diagnostic, GPU timestamp ranges intersected in the async case but not the serial controls. These observations are compatible with time slicing. They establish neither simultaneous instruction execution nor exclusive alternation.

## Results

Unprofiled, eight frames per active worker per batch. Numbers are **milliseconds per batch**, median of five restart medians, ten measured batches per arm per restart. Host time spans first release through receipt of both device completions, including IPC, submission, waits and timing-query overhead, **excluding readback and validation**. Solo arms keep the other process alive but idle. A lower value is better.

| Arm | Long host | Long GL timer | Long CUDA events | Short host |
| --- | ---: | ---: | ---: | ---: |
| GL solo | 14.337 | 14.120 | — | 0.108 |
| CUDA solo | 16.017 | — | 15.992 | 16.019 |
| GL then CUDA (`gc`) | 30.517 | 14.126 | 15.996 | 16.284 |
| CUDA then GL (`cg`) | 30.689 | 14.129 | 15.997 | 16.443 |
| Stock async | **33.879** | **31.376** | **31.781** | **16.689** |

For each restart, divide the async host median by the arithmetic mean of that restart's `gc` and `cg` medians. Long ratios: 1.10448, 1.10743, 1.10249, 1.10637, 1.10765. Short ratios: 1.02077, 1.01983, 1.02021, 1.01971, 1.02051. **Async lost to both forced orders in all five restart medians for both settings.** This is not an RLinf throughput result. The short control changes both draw count and shader cost; it does not isolate either factor.

All 600 unprofiled batches, 72 traced batches and 24 calibration batches completed their per-slot checks. The two long async device intervals each grew to almost the host duration. [CUDA events](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html) and [GL timestamps](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_timer_query.txt) measure intervals, not continuous productive work. Preemption, submission gaps, contention and clock changes could stretch them. Their elapsed times must not be added to estimate useful work, or their endpoints directly compared across APIs.

### Trace evidence: preserve the negative control and the missing data

Nsight Systems 2024.7.1 captured each paired long arm separately, one process pair per arm per job. Each export had 96 positive-duration `recurrence` kernels, 12,288 draw calls and 96 readbacks in the expected order. GPU identity was established in the workers. [Nsight GL workload rows](https://docs.nvidia.com/nsight-systems/2024.7/UserGuide/index.html#opengl-trace) are batches, not per-draw execution events. No hardware counters or system-wide switch traces were collected.

1. **E01a, original strict screen:** require `glDrawArrays` at both ends of a positive GPU interval, resolved to the API stream without waits, copies or readback inside. **Zero eligible ranges** in every arm; intersection unavailable, not zero. Each export's 280 positive ranges included 84 draw → framebuffer bind, 12 draw → readback, and 184 other bind/readback pairs. Unlike [A04](TIMING.md), deferred validation yielded ranges ending before readback.
2. **E01b, post hoc sensitivity check:** separate allocation, same compiled workers and frozen inputs. Repeated the strict screen (still zero eligible ranges). Also accepted a draw → `glBindFramebuffer` range only when both correlations resolved uniquely and the API sequence was exactly one aligned group of 128 draws followed by the bind and next draw, within the same batch. Retain the bind as part of the interval. Exclude the eighth slot, which has no following draw target. Each measured batch had **7 eligible ranges covering 896 of 1,024 draws**. The label `clean` in the modified script means this boundary rule, not proof of execution. Check the eight CUDA kernels fall between the previous and current readback phases; then intersect the unions of recorded intervals per batch on the profiler timeline. No interpolation for excluded work.

| E01b long arm | Measured batches with intersection | CUDA union (ms) | Eligible GL union (ms) | Intersection (ms) |
| --- | ---: | ---: | ---: | ---: |
| GL then CUDA | 0/10 | 176.764 | 137.799 | 0 |
| CUDA then GL | 0/10 | 174.958 | 135.936 | 0 |
| Async | 10/10 | 335.809 | 128.014 | 128.014 |

These are **sums across ten batches**, not single-batch latencies. The entire selected async GL union fell within recorded CUDA spans. A single preempted kernel can enclose other work. The zero serial intersections test the screen, not its ability to reject that explanation. Clock alignment error, scheduling and instrumentation overhead are unbounded here. Both studies had 16 severity-1 and seven severity-2 diagnostics per export, with no text matches for loss keywords; not a guarantee of completeness. No [E01 execution witness](EXPERIMENT.md) was qualified. No mechanism-on arm, resource partition, same-process experiment or simulator test ran.

## Protocol

- [Driver](baseline/pair.py): launch independent GL and CUDA executables and wait for both to acknowledge preparation. Release by pipes; alternate the first write in async batches, with no intervening acknowledgement. In forced orders withhold the second release until the first device completion. Request verification from both only after all active workers report completion. Start fresh workers for each setting and restart. Seed 42, Python `random.Random`, shuffled five-arm order, long then short; actual order in [batches.csv](baseline/batches.csv). Indices 0–1 warm up and 2–11 measure. No sample trimming. Device clocks/power and CPU affinity were not manually controlled.
- [GL](baseline/gl.cpp): surfaceless EGL, eight independent 256×256 `GL_R32UI` framebuffers, fullscreen triangle. Long: 128 two-row scissored strips per frame; short: one fullscreen draw and one recurrence round. Submit eight frames, two timestamps around the batch, [fence](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_sync.txt), flush, wait for completion with a ten-second limit. No `glFinish`, readback or swap during submission. [CUDA](baseline/compute.cu): nonblocking stream, one kernel per slot, 4,096 blocks × 256 threads, 1,048,576 words per frame, stream events and completion synchronization. Separate memory, no interop or cross-API waits in async.
- [Worker and oracle](baseline/worker.hpp): frame ID `8 × batch + slot`, index `i`, seed `i XOR (frame × 0x9e3779b9) XOR tag`, tags `0x474c0001` (GL) and `0x43550001` (CUDA). Iterate `x = 1664525 × x + 1013904223` modulo 2³². Compare **every word** after completion and before reuse to independent CPU affine composition by binary powering. For the first two slots also require rejection of each other's frame ID. Matching the same exact reference makes corresponding solo and paired outputs equal. No selected or discarded mismatches. A separate local direct-loop check exercised wrong tags, swapped IDs and last-word corruption.
- **Calibration:** four solo batches per step, discard first, target 16 ms for eight frames. Twice rescale rounds by target / median device interval, rounded to nearest and bounded to [16, 262144]; third step measures frozen choice. GL rounds → median ns: 1024 → 372800, 43948 → 14263008, **49300 → 15988128**. CUDA: 1024 → 2314560, 7079 → 14002496, **8089 → 16046144**. Short setting keeps CUDA unchanged. No later tuning.

## Reproduction and evidence

Base `bc485e2` with local F01, A01–A04 records and artifacts plus [baseline file hashes](baseline/SHA256SUMS). [A02](PREFLIGHT.md) input hashes unchanged. Staged sources matched local hashes. Generated `identity.inc` from the A02 selection prefix; SHA-256 `7940124c1c882f939b3510ee873c6397cb3a876407268aada36efb627b68781a`. [Build](baseline/build.sh) with `cuda/12.6.2`, g++ and nvcc `-arch=sm_80`; [main run](baseline/run.sh) and [diagnostic](baseline/bind-trace.sh) with `nvhpc/25.1`, Python 3.9.21, Nsight Systems 2024.7.1.84-247135125610v0, SQLite export schema 3.16.3. [Strict analyzer](baseline/screen.py) and [diagnostic change](baseline/bind-screen.patch) generate the two screens. All unchanged binaries reused in E01b.

Both jobs: OSC Ascend `debug-nextgen`, Linux `5.14.0-570.154.1.el9_6.x86_64`, A100-PCIE-40GB, 40,960 MiB, capability 8.0, default compute mode, MIG disabled, driver 580.95.05, CUDA runtime/driver APIs 12.6/13.0, NVIDIA desktop GL 4.6.0, EGL 1.5. Each job independently repeated A02. Slurm GPU 1 mapped to CUDA-visible 0, PCI `81:00.0`. NVML, sole CUDA device, one of four EGL handles and live GL context matched by UUID within each job. No claim of identical physical hardware between jobs or independently verified exclusive access. No MPS configuration changes, privileged operations, external support request or public upload.

| Run (UTC) | Submitted | In-task window | Slurm elapsed / limit | State |
| --- | --- | --- | --- | --- |
| E01a `baseline` | 22:35:13 | 22:35:16–22:35:52 | 38 s / 10 min | COMPLETED `0:0` |
| E01b `bind-trace` | 22:37:25 | 22:37:30–22:37:45 | 17 s / 5 min | COMPLETED `0:0` |

Each requested one GPU, one node, four CPUs and `nsight`; `sacct` reported one A100, 16,108 M memory, `billing=4`, `nsight` requested 1, allocated 0 as expected for [no_consume](PROFILING.md). Use a private staging directory with sibling `baseline` and `preflight` directories. From `baseline`, after a scheduler shape check, effective commands (account and job identifiers omitted):

```bash
# Login build shell
module load cuda/12.6.2
bash build.sh
# Fresh login shell for submissions
module load nvhpc/25.1
umask 077
opts=(--account="${ACCOUNT:?authorized OSC project}" --partition=debug-nextgen --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1,nsight --immediate=240)
srun "${opts[@]}" --time=00:10:00 --job-name=baseline bash run.sh
# Separate diagnostic, after observing original endpoint pairs
patch -F0 -o bind_screen.py screen.py < bind-screen.patch
srun "${opts[@]}" --time=00:05:00 --job-name=bind-trace bash bind-trace.sh
sacct -X -j "$JOB_ID" -P -o State,Elapsed,ExitCode,AllocTRES,ReqTRES,Timelimit,Partition
```

Actual launch wrappers also collected UTC timestamps, kernel and Python versions and the private job ID for accounting; stdin was `/dev/null`. Raw reports and SQLite exports can contain identifiers; they stayed in private temporary job directories with exit cleanup and were not retained. Staged files removed. Account, login, host, job IDs and UUIDs omitted. [Unprofiled CSV](baseline/batches.csv) matched the remote checksum. [Trace CSV](baseline/traces.csv) combines the two reduced outputs by arm and batch. Times in ns; `first` identifies release order, zero in an inactive timer column means idle, `NA` means missing evidence. No individual GPU timestamps retained. The original strict filter is not retroactively replaced.

**Decision:** keep stock async as the reference for a future matched mechanism, not evidence of a speedup. Prioritize an authorized execution-level discriminator capable of rejecting preemption. Resolve the [counter and system-scope restrictions](PROFILING.md) before interpreting scheduler behavior. No basis yet for deploying an unsupported mechanism or claiming LIBERO benefit.
