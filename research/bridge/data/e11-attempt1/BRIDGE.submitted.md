# E11 — does the compute-only-route contrast transfer to native OpenGL?

**Status: preregistration. No job has run and no result exists.** Written 2026-12-30T05:29Z, before any E11 build or job on the target. Base revision `7132eed`; local changes: this record and `research/bridge/`. Follows [E07](DOMAIN.md#e07-only-the-compute-only-route-compresses) and the [E11 plan](PLAN.md). No pilot and no calibration. Decision rules do not change after collection; any earlier change is listed under [amendments](#amendments).

## Question

In E07, PTX launched into a Vulkan compute-only queue compressed beside a Vulkan graphics chain, and native CUDA launch did not. Does that route contrast also appear when the graphics client is a native EGL OpenGL context instead of a Vulkan queue?

This is a cross-client stress test of one observed contrast. It is **not** a test of driver causality, simultaneous instruction issue, SM occupancy, spatial partitioning or exclusion.

[Inference] Hypothesis: the contrast transfers (GL with embedded PTX compresses; GL with native CUDA does not). Nothing establishes how the driver schedules a GL context beside a Vulkan compute queue; every outcome below is open.

## Design

One binary, `./host base ROUTE GFX`, `ROUTE` = `compute` or `native`, `GFX` = `vk` or `gl`. One process per restart and cell; 16 processes, one job, no conditioning process, no retry, replacement or exclusion.

| Cell | Graphics client | PTX route |
| --- | --- | --- |
| A | Vulkan graphics queue (family queue 0) | embedded `VK_NV_cuda_kernel_launch`, compute-only family (E07 `compute`) |
| B | Vulkan graphics queue | native `cuLaunchKernel`, nonblocking stream (E07 `native`) |
| C | native EGL OpenGL context | embedded, as A |
| D | native EGL OpenGL context | native, as B |

A is the positive arm; A and B together repeat E07's contrast under the E11 binary.

Restart order (Williams): `ABDC`, `BCAD`, `CDBA`, `DACB` for restarts 0–3.

### Held fixed

- **Workload.** E07 `base`: 1048576 rounds of `x ^= x >> 16; x = x * 1664525 + 1013904223` per side; graphics is one fragment with seed `s ^ 0x80000000`, PTX is 1×32 threads with lane seeds `s + i`.
- **Shaders and PTX.** The frozen E07 SPIR-V pair, and `base.ptx` built from the frozen `queue/kernel.cu`; it must be byte-identical to [E07's PTX](domain/data/e07-attempt1/base.ptx). The GL fragment shader is the same recurrence with uniforms instead of push constants and a `std430` result buffer; it is compiled by the GL driver, so it is **not** the same machine code.
- **Schedule.** E07's: 8 blocks of the six arms `gfx, ptx, gp, pg, dual_gp, dual_pg` per process, blocks 0–1 warm-up, order and seeds from master seed 42 by restart and block. All four cells of a restart see identical requests.
- **Device.** Every cell creates the same Vulkan device and allocations; only `gl` cells also create an EGL context. Vulkan, CUDA and, in `gl` cells, the EGL device and the live GL context must report the same device UUID. No identifier is printed.
- **Independence.** The two workloads share no memory, objects or synchronization; there is no CUDA–GL or Vulkan–GL interop.
- **Timing.** Host steady clock. `elapsed_ns` runs from the first submission to completion of all the arm's work; dual arms submit both sides before waiting; `skew_ns` runs from the same start to return of the second submission call. Poisoning, recording, readback and checking are outside. GL submission is draw, `glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT)`, fence, `glFlush`; completion is `glClientWaitSync` with a 2 s timeout; the poison upload is fenced and waited before timing.

## Controls and validity

| Control | What it catches |
| --- | --- |
| Forced serial arms `gp`, `pg` | an elapsed-time gain that does not depend on submitting both before waiting |
| Poisoned outputs, checked by the host against its CPU oracle | work that did not run or a stale result |
| Wrong-seed rejection in the host (each side, each process) and again in the offline replay | an oracle that accepts anything |
| Full offline CPU replay of every retained word, warm-ups included | wrong or substituted output |
| A and B | loss of the E07 contrast in this binary, session or device |
| Solo comparability gates | a contrast produced by one side or route doing different-duration work |

### Global validity

Any failure makes the verdict **Inconclusive** and no timing is reported:

- all 16 processes, in the preregistered order, exit 0, with the preregistered command;
- `status.json` complete without error; recorded protocol equal to this one; endpoint clock snapshots complete with MIG exactly `Disabled`;
- CSV and stderr hashes unchanged since collection;
- every required binary and source hash equal to `build.sha256` or `manifest.sha256`, every source equal to the local file, SPIR-V equal to the frozen pair, and `base.ptx` equal to E07's;
- host gates: mode and route, the `bridge: gfx=… route=…` marker once, `uuid_match=1`, the queue choice and backend of the route, both wrong-seed rejections, no output mismatch; in `gl` cells `bridge: egl_uuid_match=1 gl_uuid_match=1` exactly once, and in `vk` cells no such line;
- 48 rows per process matching the schedule and seeds, all checked counts, words within `uint32`, `skew_ns ≤ elapsed_ns`;
- exact replay of every word, and rejection of each process's first `gfx` and `ptx` solo vectors under seed `s ^ 0x40000000`.

### Cell labels

Per cell and restart, over blocks 2–7, take each arm's median; restarts are never pooled.

- `C = max(dual_gp, dual_pg) / min(gp, pg)`; `Q = max(dual_gp, dual_pg) / (gfx + ptx)`. A restart compresses if `C ≤ 0.80` and `Q ≤ 0.80`.
- **Skew gate:** in each restart and each dual order, at least 5 of 6 rows have `skew_ns < 0.10 × min(gfx, ptx)`.
- **Balance gate:** in each restart, the larger solo median is at most 1.5 times the smaller. With more imbalance the threshold leaves little or no room to detect compression (above a ratio of 4, `Q ≤ 0.80` is impossible).

| Cell label | Condition |
| --- | --- |
| **Inconclusive** | either gate fails in any restart |
| **Candidate compression** | 4/4 restarts compress |
| **Criterion not met** | 0/4 |
| **Mixed** | otherwise |

### Comparability

In all four restarts, both `gfx` and `ptx` solo medians must be:

- within a factor 1.10 between A and B, and between C and D (route comparison within a graphics client);
- within a factor 1.25 between A and C (embedded route across clients).

## Decision rule

Apply in order; the first match is the verdict.

| Step | Condition | Verdict |
| --- | --- | --- |
| 1 | a global failure, any cell Inconclusive, or comparability fails | **Inconclusive** |
| 2 | A is not Candidate compression, or B is not Criterion not met | **Inconclusive** (positive control) |
| 3 | D is Candidate compression, whatever C is | **Native GL candidate: follow-up required** |
| 4 | C Candidate compression and D Criterion not met | **Contrast transfers** |
| 5 | C and D both Criterion not met | **No transfer under test** |
| 6 | anything else | **Unresolved** |

### What would falsify the hypothesis

With steps 1 and 2 passed, "the route contrast transfers to native GL" is rejected by C Criterion not met with D Criterion not met (step 5), or by D Candidate compression whatever C is, including Mixed (step 3, the contrast is not selective). Otherwise a Mixed C or D (step 6) neither supports nor rejects it. An Inconclusive verdict says nothing about transfer.

### Interpretation

- **Contrast transfers:** beside this GL client, the embedded compute-only route shortened the combined elapsed time and native CUDA did not, at this workload. It motivates, and does not establish, an overlap study for GL.
- **No transfer under test:** neither route met the criterion beside GL, although the Vulkan contrast reproduced in the same job. It does not show that GL and compute cannot progress jointly.
- **Native GL candidate:** native CUDA compressed beside GL, unlike beside Vulkan in E07 and cell B. It needs its own replication before any claim.
- No verdict shows instruction overlap, occupancy, partitioning, a driver cause or LIBERO/RLinf throughput.

Every analysable run reports each cell's absolute medians, `C`, `Q`, solo ratio, skews, and the cross-cell solo ratios, pass or fail.

## Alternatives considered

| Alternative | Why not |
| --- | --- |
| Two processes, as [E01](BASELINE.md) and RLinf | Adds process-level context and channel scheduling to the client change; E01 remains the reference for that split. A later question. |
| CUDA–GL interop | Introduces maps and synchronization that couple the workloads under test. |
| GL through Zink (translated to Vulkan) | A different backend with its own correctness; it would not test a native GL client. |
| GL arms only, against E07 data | No same-job positive control; driver, clocks and binary would differ. |
| Device-clock bins (E06b) | Cross-API clock behaviour is unverified and the earlier serial diagnostic was misdesigned; first establish whether there is an elapsed-time contrast to explain. |
| Pilot or calibration | Workloads are E07's unchanged; tuning on outcomes would weaken the test. |

## Coverage

Covered: one A100-PCIE-40GB (non-MIG), one driver, one job, a single process holding both clients, one-fragment graphics and a 32-thread PTX chain, both submission orders, 4 restarts × 6 measured blocks per arm and cell.

Not covered: separate processes, CUDA runtime or PyTorch, MuJoCo/LIBERO rendering, geometry, textures or larger rasters ([E08](DOMAIN.md#e08-criterion-not-met-in-all-four-conditions) found no compression for wider workloads), GLX or windowed contexts, other GPUs or drivers, and memory or bandwidth contention.

## Residual confounds

- GL and Vulkan differ in shader compiler, submission and flush path, wait method and driver threading. A solo gate bounds duration differences, not these.
- A `gl` cell has two API clients and contexts where a `vk` cell has one; an effect could come from context count and not from GL.
- The native route differs from the embedded one in context, launch path, output allocation and wait method, as in [E04](LAUNCH.md#tradeoffs-and-limits).
- In `gl` dual arms the host waits in the arm's order on two unrelated primitives (GL sync, Vulkan fence or CUDA poll). Both sides are already submitted, so this can add host latency to `elapsed_ns` but not gate either side.
- One fragment may bring helper invocations. Clocks are sampled only before and after each process.
- `C` and `Q` are decision thresholds, not confidence bounds; four restarts in one job are not independent sessions.

## Provenance and method

Code: [`bridge/`](bridge/) — `host.patch` over the frozen [`domain/host.cpp`](domain/host.cpp), `gl.hpp`/`gl.cpp`, `build.sh`, `run.py`, `job.sh`, `analyze.py` and tests. No file under `queue/` or `domain/` is edited. The analyzer reuses the frozen E07 row checks, timing labels and [`replay.cpp`](domain/replay.cpp).

The staged tree is hashed (`manifest.sha256`, paths relative to `research/`), built once on the login node with CUDA 12.6.2 (`build.sha256`, paths relative to `bridge/`), and run once by a single one-GPU job: 5 min limit, 240 s limit on the run, `debug-nextgen`. `out/provenance.json` records hashes, revision and protocol; `out/status.json` the commands, order, exit codes, clocks and file hashes; `env.txt` the toolchain. Account, user, host, job and device identifiers are not recorded; `job.sh sanitize` checks.

### Commands

```sh
# workstation, no GPU: analyzer and schedule tests (needs Python 3 and a C++17 compiler)
cd research/bridge && python3 -B -m unittest test_analyze test_run

# workstation: stage, then transfer NEWDIR privately
bash job.sh stage NEWDIR

# login node: one build, then one job
cd NEWDIR/bridge && bash job.sh build
sbatch --account="$ACCOUNT" --partition=debug-nextgen --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --gres=gpu:1 --time=00:05:00 --job-name=e11 --output=job.log job.sh run

# workstation: after fetching the job directory to DIR
cd research/bridge && bash job.sh sanitize DIR
python3 -B analyze.py DIR/out     # prints and writes DIR/out/summary.json
```

`analyze.py OUTDIR` reads `build.sha256` from `OUTDIR/..` and `manifest.sha256` from there or one level higher, and compares sources with the local `research/` tree, so run it from the revision that was staged. After collection, an independent raw reduction from the CSVs is mandatory before a verdict is reported.

## Amendments

None.

## Outcomes

Not run.
