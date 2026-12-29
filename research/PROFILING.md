# A03 — can Ascend expose both GPU workloads to Nsight?

**2026-12-29 · Partial trace visibility; measurement qualification failed.** A CUDA kernel was visible on the GPU timeline. Two correct offscreen renders produced host API records but no exported GL GPU workload ranges. Neither counter probe returned measurements. GPU context-switch tracing was held for scope clarification. **This is a measurement blocker, not a result about concurrency or time slicing.**

**Subsequent evidence:** [A04](TIMING.md) tested the proposed repeated-draw control. Application timestamps worked even for short draws; only the longer batches produced GPU ranges, all ending at readback. A04 did not retry the counters.

## Question and design

Can the approved one-GPU, ten-minute Ascend job observe the isolated workloads needed by [E01](EXPERIMENT.md) without elevated privileges? Require a positive-duration CUDA kernel record and an offscreen GL **GPU** workload record, correct outputs on the same device, and separately assess available scheduling and counter evidence. No concurrent submission, simulator, workload comparison or timing benchmark. One attempt per configuration, fixed order, no random inputs or seed.

First repeat the [A02 identity and correctness checks](PREFLIGHT.md). Then profile its CUDA kernel and original GL triangle separately. The [2024.7 CLI trace list](https://docs.nvidia.com/nsight-systems/2024.7/UserGuide/index.html#opengl-trace-using-command-line) includes `glDrawArrays` but not `glBegin`/`glEnd`, so also draw the same three vertices with a client vertex array, keeping the same framebuffer, exact CPU oracle and no swaps. Check device sampling separately from a single CUDA kernel counter. Each tool exits before the next starts. CPU sampling and CPU scheduling traces disabled.

**Scope decision:** `nsys profile --help` marks `--gpuctxsw` system scope. [NVIDIA 2024.7](https://docs.nvidia.com/nsight-systems/2024.7/UserGuide/index.html#gpu-context-switch) describes records from all processes, including masked activity from other users, even for normal-user collection. No job-only filter established. A single GPU on a shared node is not node isolation. Do not collect these events pending OSC guidance on scope and isolation. This is not a measured permission denial. GPU Metrics was restricted to `cuda-visible` after verifying the sole visible GPU. No monitoring, permissions, clock or driver changes made by the investigator.

## Execution record

- Base `bc485e2` with uncommitted F01/A01/A02 research records and probes, plus the three A03 inputs below. The original [A02 input hashes](PREFLIGHT.md) matched. SHA-256 of each new input agreed locally and on Ascend. No user data or simulator assets. The charge project was the one the user approved for A02 and A03.
- Ascend `debug-nextgen`, Slurm 26.05.6. `sbatch --test-only` accepted the requested shape before the single `srun`. Submitted 22:15:34 UTC; in-task timestamps 22:15:52–22:16:05. `sacct -X`: **FAILED**, exit `1:0`, elapsed `00:00:17`, limit `00:10:00`, 1 node, 4 CPUs, 16,108 M memory, one A100, `billing=4`. Failure reflects the counter-tool errors below, not the rendering checks or wall-time limit.
- `ReqTRES` contained `gres/nsight=1`, `AllocTRES` contained `gres/nsight=0`. The partition advertised `nsight:no_consume:1`; [Slurm documents zero in this case](https://slurm.schedmd.com/sacct.html#OPT_AllocTres). This is not evidence the option was dropped. [OSC documents a scheduler-controlled DCGM opt-out](https://www.osc.edu/resources/technical_support/known_issues/nsight_gpu_profiler_not_working_due_to_dcgm_conflict); actual monitoring state was not independently verified.
- Linux `5.14.0-570.154.1.el9_6.x86_64`, Python 3.9.21, `nvhpc/25.1`, Nsight Systems `2024.7.1.84-247135125610v0`, Nsight Compute `2024.3.2.0` build 34861637. A100-PCIE-40GB, 40,960 MiB, capability 8.0, default compute mode, MIG disabled, driver 580.95.05, CUDA runtime/driver APIs 12.6/13.0, EGL 1.5, NVIDIA desktop GL 4.6.0.
- **Remapping observed:** Slurm GPU `1`, CUDA visibility `0`. One CUDA device matched NVML by UUID (PCI `81:00.0`). Four EGL handles, one direct 16-byte match; the GL context UUID also matched. Never select a graphics device just by CUDA ordinal.

| Input | SHA-256 at execution |
| --- | --- |
| [profile.sh](preflight/profile.sh) | `b40ca3ea11b4c1f6c90b99316b8b990da98b963434197cf10f21c48f110d94cf` |
| [trace_summary.py](preflight/trace_summary.py) | `06ee7ec8c23225b7bc7047410d2910507db0d408b9baa51e611185e6f470155c` |
| [draw-arrays.patch](preflight/draw-arrays.patch) | `db733ce4085f6890d2916115718e114db673e4d140aed4d0710a7dc095c3292b` |
| Derived `arrays.cpp` | `9d5e7c256c1d90a7fc6c42be675e5317c62e45b70afd8032614afba6955379df` |

In a private staging directory on Ascend, use the [A02 build commands](PREFLIGHT.md) through compilation only (`cuda/12.6.2`, nvcc V12.6.77, g++ 11.5.0). Build the additional variant as follows, then use a fresh login shell in that directory for submission. The authorized account is omitted. These are reproduction commands, not authorization to rerun.

```bash
patch -F0 -o arrays.cpp egl.cpp < draw-arrays.patch
g++ -std=c++17 -Wall -Wextra -I"$cuda/include" arrays.cpp -L"$cuda/lib64/stubs" -lcuda -lEGL -lOpenGL -o arrays
sha256sum arrays.cpp arrays
```

```bash
module load nvhpc/25.1
umask 077
srun --account="${ACCOUNT:?approved project required}" --partition=debug-nextgen \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1,nsight --time=00:10:00 \
  --job-name=gl-nsight --immediate=240 bash -c 'date -u +%FT%TZ; printf "%s\n" "$SLURM_JOB_ID" > jobid; uname -smr; python3 -V; bash profile.sh; rc=$?; date -u +%FT%TZ; exit "$rc"' </dev/null
sacct -X -j "$(<jobid)" -P -o State,Elapsed,ExitCode,AllocTRES,ReqTRES,Timelimit,Partition
```

## Observations

The unprofiled A02 repeat passed. Captures below ran in sequence with a 75-second limit each. Success here means the requested records actually appeared, not just a zero CLI exit.

| Capture | Observed output and SQLite evidence |
| --- | --- |
| CUDA, `--trace=cuda` | Exit 0. 100,003/100,003 correct. One positive-duration `CUPTI_ACTIVITY_KIND_KERNEL` row, short name `affine`. |
| Original GL, `--trace=opengl --opengl-gpu-workload=true` | Exit 0. 820 foreground + 3,276 background, zero mismatches. Nine positive-duration `OPENGL_API` rows, including one `glClear` and one `glReadPixels`. **`OPENGL_WORKLOAD` absent.** |
| Array GL, same options | Exit 0. Identical exact pixel counts. Ten positive-duration API rows, including one each of `glClear`, `glDrawArrays`, `glReadPixels`. **`OPENGL_WORKLOAD` absent.** |
| Nsight Systems GPU Metrics, `--gpu-metrics-devices=cuda-visible --gpu-metrics-frequency=1000` | Exit 1, no export. Installed CLI help listed `cuda-visible`, but execution printed `Illegal --gpu-metrics-devices argument: cuda-visible.` and `Already under profiling.` No kernel or sample result for this invocation. |
| Nsight Compute, `--metrics sm__cycles_elapsed.max` | `--clock-control none --cache-control none`, `affine`, one launch. Connected, warned that clocks/caches were uncontrolled, then `Failed to prepare kernel for profiling`, `Unknown Error on device 0`, and `Failed to profile "affine"`. Profiler reported application return code 9 during shutdown. No counter value or correctness result from this invocation. |

The CUDA export had ten severity-1 and one severity-2 diagnostic events; each GL export had six severity-1 events. No diagnostic text matched `drop`, `lost` or `overflow`; this does not establish complete data. Raw Nsight reports and SQLite exports may contain identifiers. They stayed under a private temporary directory with exit cleanup, not in Git or the Project. Only the above reduced observations were retained. Staged files were removed. No job remains active.

## Interpretation and next actions

- NVIDIA describes [GL GPU ranges as batches measured with timer queries](https://docs.nvidia.com/nsight-systems/2024.7/UserGuide/index.html#opengl-trace), not individual draw execution. The array variant confirms interception of a draw call. It did **not** recover a GPU interval. One short no-swap frame cannot distinguish insufficient batching or finalization from a path or tool limitation. Do not substitute host API spans.
- [GPU Metrics limitations](https://docs.nvidia.com/nsight-systems/2024.7/UserGuide/index.html#gpu-metrics-limitations) include competing counter subscribers. No simultaneous collectors were launched by this script. The errors identify neither a subscriber nor a permission policy. The `nsight` request, accounting and errors do not establish that DCGM was active, nor that OSC disallows counters. A CUDA-only counter would not prove cross-API concurrency anyway.
- **Before another charged job:** prepare a longer repeated no-swap GL control with explicit flush/completion, in-application GPU queries and the same exact readback, plus a short-draw control. Test whether GPU batches appear under the same capture settings. Independent GL and CUDA clocks are not a common timeline. Separately obtain approved OSC guidance on profiling-resource availability and whether GPU switches can be confined to an authorized allocation. Do not request broader capture, change monitoring or rerun without approval. Until a common execution witness is qualified, defer the E01 overlap verdict.
