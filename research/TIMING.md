# A04 — timing offscreen OpenGL on Ascend

**2026-12-29 · GL timer path passed; Nsight coverage partial.** Can we time no-swap GPU work independently of Nsight, and can the profiler see it when a batch contains more draws? Yes to the first. Both 128-draw captures produced GPU ranges, while both one-draw captures did not. **Every reported GPU range ended at `glReadPixels`.** None qualifies as an isolated draw interval for the [E01 overlap test](EXPERIMENT.md).

**Subsequent evidence:** [E01a/b](BASELINE.md) used fences and deferred validation. The first seven targets per eight-frame batch had identifiable draw-to-next-bind ranges. Their intersection with CUDA spans does not establish simultaneous execution.

## Controls and acceptance criteria

One approved single-GPU job, ten-minute limit, same authorized project as [A03](PROFILING.md). Repeat [A02](PREFLIGHT.md) to verify the device and output before the GL-only controls. No CUDA work concurrent with rendering, no GPU Metrics, system-wide context switches, `ncu`, driver or permission changes.

- **Short / long:** draw the same triangle 1 or 128 times in each batch. Surfaceless EGL, desktop GL, no swaps. Keep `glFlush`, `glFinish`, readback, validation and batch count identical. Each of six fresh processes runs two warmups and 16 measured batches. Fixed order; no random inputs or seed.
- **Exact oracle:** 64×64 linear RGBA8 FBO, dithering off, `GL_ONE,GL_ONE` additive blending. For batch `b` starting at 0, clear to `(0,0,64+b,32)` and add `(1,tag,0,1)` per draw, `tag=1` for even batches and 0 otherwise. Expect `(n,n×tag,64+b,32+n)` on the 820 covered pixels for `n` draws and the clear color on all 3,276 others. No channel saturates. The blue channel distinguishes every batch, red tests accumulation. This checks actual 8-bit behavior here, not a guarantee of identical rounding on all drivers.
- **Timer / plain:** in timer mode insert two `glQueryCounter(GL_TIMESTAMP)` calls, after the clear and after the draw loop. Flush and finish **after** the second marker, read pixels, then retrieve both 64-bit results. Require meaningful counter width, ordered timestamps and positive measured deltas for timing. Plain mode issues no application queries. [Khronos ARB_timer_query](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_timer_query.txt) defines timestamps after preceding commands' effects are realized. The difference is elapsed GL timeline time, not active cycles. Submission gaps, stalls and scheduling can contribute. Calling `glFinish` between batches serializes this diagnostic; do not carry it into a concurrent hot loop.
- **Profiler:** collect per-process OpenGL API and GPU workload records separately. Count positive-duration `OPENGL_WORKLOAD` rows and inspect first/last operation names. [Nsight Systems 2024.7](https://docs.nvidia.com/nsight-systems/2024.7/UserGuide/index.html#opengl-trace) uses timer queries for groups of operations. Its rows are not one per draw. Plain mode controls for adding application queries. No CPU API interval is a substitute for a GPU interval.

## Observations

A02 passed again: 100,003 correct CUDA outputs and exact image. Each GL process matched the CUDA UUID. In the six A04 controls, all **108 batches / 442,368 pixel comparisons** passed, including warmups. All four timer cases reported 64 counter bits; all 72 deltas were positive and ordered. The [per-batch data](preflight/a04-timings.csv) retain all warmups. Columns are separate runs, not simultaneous samples.

| Run order | Draws per batch | Application timer min / median / max (ns, 16 measured) | Nsight API rows | `glDrawArrays` calls | Positive GPU ranges |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Standalone, timer | 1 | 2,752 / **3,744** / 4,416 | — | — | — |
| 2. Standalone, timer | 128 | 7,712 / **8,592** / 9,632 | — | — | — |
| 3. Traced, plain | 1 | — | 114 | 18 | table absent |
| 4. Traced, plain | 128 | — | 2,400 | 2,304 | 27 |
| 5. Traced, timer | 1 | 2,144 / **2,176** / 2,304 | 187 | 18 | table absent |
| 6. Traced, timer | 128 | 6,080 / **6,832** / 8,448 | 2,473 | 2,304 | 27 |

All four captures exited 0. API counts include warmups, 18 clears and 18 readbacks per capture. In **each** long capture, all 27 GPU spans were positive: 13 `glClear` → `glReadPixels`, one `glDrawArrays` → `glReadPixels`, 13 `glReadPixels` → `glReadPixels`. These counts do not establish one-to-one batch coverage. Each export contained six severity-1 diagnostics and no diagnostic text matching `drop`, `lost` or `overflow`; that is not proof of completeness.

## Interpretation and decision

- The missing workload table in A03 was not evidence that offscreen rendering is inherently invisible. A04 shows a no-swap case with GPU records and another with none under the same capture settings. Longer batches changed both draw count and duration; no minimum threshold or internal cause established.
- The longer loop had a larger median in both settings. Traced medians were lower than standalone medians. With one process per condition, fixed order, uncontrolled clocks and instrumentation effects, **do not infer a speedup, stable overhead, or per-draw cost**. The first traced warmups were 44,128 and 143,264 ns, excluded by design.
- Keep application timestamps for GL-local timing. Next isolate the draw from synchronization and readback: bracket a batch, issue a fence and flush, defer timer retrieval and pixel checks until a later batch, and verify which operations the profiler groups. Keep a serial control and validate every slot before reuse. Do not subtract GL timestamps from CUDA events. Cross-API execution evidence, counter access and authorization for any system-scope trace remain unresolved. No overlap, partitioning or training test was performed.

## Provenance and reproduction

Base `bc485e2`, local F01 and A01–A03 records and probes plus the A04 inputs below. The three A02 inputs and A03 `draw-arrays.patch` and `trace_summary.py` retained their recorded hashes; local and staged hashes agreed. The private staging directory was removed. Profiler files were transient, under a private job directory with exit cleanup; only aggregate trace evidence and GL deltas are retained. Account, node, job ID and raw UUID omitted.

| Artifact | SHA-256 |
| --- | --- |
| [timed-draw.patch](preflight/timed-draw.patch) | `c24f69a9eea080c11a3941e9da0a7cee7806bc0563e34c52668e302b443acda3` |
| [timing.sh](preflight/timing.sh) | `94e4e35eacdc4c36e4ca1277ea63bbfbaea4bd1774dc24d41a3b867deed582c6` |
| Derived `timed.cpp` | `5e6bbe9555885a836fef7c39e5a9694548274df6451d7eba3ed18162047f8f4f` |
| [a04-timings.csv](preflight/a04-timings.csv) | `8c774c1a23471c6f551363428ff367a2c6502fd066fc3df1dffedcd98111b958` |

Ascend `debug-nextgen`, NVIDIA A100-PCIE-40GB, 40,960 MiB, compute capability 8.0, compute mode Default, MIG disabled. Slurm token `0`, CUDA visibility `0`, PCI `25:00.0`, sole visible CUDA UUID matched NVML and the GL context, one direct match among four EGL handles. Driver 580.95.05, CUDA runtime 12.6 / driver API 13.0, EGL 1.5, NVIDIA GL 4.6.0. Linux `5.14.0-570.154.1.el9_6.x86_64`, Python 3.9.21, `nvhpc/25.1`, Nsight Systems `2024.7.1.84-247135125610v0`.

Use [A02 build commands](PREFLIGHT.md) through compilation only (`cuda/12.6.2`), then from the staged directory:

```bash
patch -F0 -o arrays.cpp egl.cpp < draw-arrays.patch
patch -F0 -o timed.cpp arrays.cpp < timed-draw.patch
g++ -std=c++17 -Wall -Wextra -I"$cuda/include" timed.cpp -L"$cuda/lib64/stubs" -lcuda -lEGL -lOpenGL -o timed
sha256sum arrays.cpp timed.cpp timed
```

Submission in a fresh login shell after a successful `sbatch --test-only` shape check. These commands document the completed job, not authorization to rerun.

```bash
module load nvhpc/25.1
umask 077
srun --account="${ACCOUNT:?approved project required}" --partition=debug-nextgen \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1,nsight --time=00:10:00 \
  --job-name=gl-timing --immediate=240 bash -c 'date -u +%FT%TZ; printf "%s\n" "$SLURM_JOB_ID" > jobid; uname -smr; python3 -V; bash timing.sh; rc=$?; date -u +%FT%TZ; exit "$rc"' </dev/null
sacct -X -j "$(<jobid)" -P -o State,Elapsed,ExitCode,AllocTRES,ReqTRES,Timelimit,Partition
```

Submitted 22:25:53 UTC; in-task timestamps 22:26:01–22:26:15. Slurm `COMPLETED`, exit `0:0`, elapsed `00:00:17`, limit `00:10:00`, one node, four CPUs, 16,108 M memory, one A100, `billing=4`; as in A03, `nsight` requested 1, accounted 0 (`no_consume`). No further job submitted.
