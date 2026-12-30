# E12 — does the compute-only-route contrast survive splitting the two queues across logical devices?

**Status: preregistration. No job has run and no result exists.** Written 2026-12-30, before any E12 build or job on the target. Base revision `325188b603df1dbbfadfbe87f49fd6fa4f3ff5d6`; local changes: this record and `research/split/`. Follows [E07](DOMAIN.md#e07-only-the-compute-only-route-compresses) and [E11](BRIDGE.md). No pilot and no calibration. Decision rules do not change after collection; any earlier change is listed under [amendments](#amendments).

## Question

In E07 and E11 cell A, a Vulkan graphics chain and PTX launched into a compute-only queue of the **same logical device** compressed. Does the elapsed-time contrast remain when the compute-only queue that receives the PTX belongs to a **second logical device** of the same physical GPU?

No outcome identifies a mechanism, or shows native OpenGL overlap, simultaneous instruction issue, SM occupancy, spatial partitioning or exclusion.

## Design

One binary, `./host CELL`, one instance and the one CUDA-UUID-matched physical device per fresh process. One process per restart and cell; 16 processes, one bounded one-GPU job, no conditioning process, no retry, replacement or exclusion.

| Cell | Logical devices | Graphics submitted on | PTX submitted on | Idle GL context | Role |
| --- | --- | --- | --- | --- | --- |
| A | 1 | first | first | no | positive control (E07 `compute`) |
| B | 2 | first | **second** | no | active split |
| C | 1 | first | first | **yes** | idle GL co-presence, reported separately |
| D | 2 | first | first | no | matched control: second device exists, never submits |

Restart order (Williams): `ABDC`, `BCAD`, `CDBA`, `DACB` for restarts 0–3.

### Held fixed

- **Workload.** E07 `base`: 1048576 rounds of `x ^= x >> 16; x = x * 1664525 + 1013904223` per side; graphics is one fragment with seed `s ^ 0x80000000`, PTX is 1×32 threads with lane seeds `s + i`.
- **Shaders and PTX.** The frozen E07 SPIR-V pair and `base.ptx` from the frozen `queue/kernel.cu`, byte-identical to [E07's PTX](domain/data/e07-attempt1/base.ptx).
- **Graphics.** Queue 0 of the graphics family on the first device, in every cell.
- **Device configuration.** Every logical device comes from one create info: same physical device, extension, features, queue families, queue counts and priorities (E07's). In B and D both devices hold the PTX module, output buffer, command pool and fence; the inactive side is never recorded or submitted.
- **Idle GL (C).** The E11 surfaceless NVIDIA EGL context ([`bridge/gl.cpp`](bridge/gl.cpp) and its UUID gates), current on the host thread, `glFinish` before the first trial, no draw.
- **Independence.** No interop and no memory, object or synchronization shared between the two sides or devices.
- **Schedule.** E07's: 8 blocks of the six arms `gfx, ptx, gp, pg, dual_gp, dual_pg` per process, blocks 0–1 warm-up, order and seeds from master seed 42 by restart and block. All four cells of a restart see identical requests.
- **Timing.** Host steady clock from the first submission to completion of all the arm's work. Every dual arm makes both submissions, then waits for the graphics fence and then the PTX fence. `skew_ns` runs from the same start to return of the second submission call. Poisoning, recording, readback and checking are outside.

## Validity

### Global

Any failure makes the verdict **Inconclusive** and no timing is reported:

- all 16 processes, in the preregistered order, exit 0, command `./host CELL`;
- `status.json` complete without error; recorded protocol equal to this one; endpoint clock snapshots complete with MIG exactly `Disabled`;
- CSV and stderr hashes unchanged since collection;
- every required binary and source hash equal to `build.sha256` or `manifest.sha256`, every source equal to the local file, SPIR-V equal to the frozen pair, `base.ptx` equal to E07's, and the revision staged in `base-revision` equal to the recorded one and to `325188b603df1dbbfadfbe87f49fd6fa4f3ff5d6` in full;
- one GPU name and driver version in all 32 endpoint snapshots; identical host device, extension, feature, queue-family, queue-choice and backend lines (every `host:` line but the wrong-seed ones) in all 16 processes; identical GL vendor, renderer and version in the four C processes;
- host log: `uuid_match=1`; E07's compute-only queue choice (distinct families, index 0) and embedded backend; the line `split: cell=… devices=… gfx_owner=… ptx_owner=… idle_gl=…` once, equal to the table above; in B and D only, `split: distinct_devices=1 identical_config=1` once; in C only, `bridge: egl_uuid_match=1 gl_uuid_match=1` once; both wrong-seed rejections and no output mismatch;
- 48 rows per process matching the schedule, seeds and rounds, all checked counts, words within `uint32`, `skew_ns ≤ elapsed_ns`;
- exact offline CPU replay of every retained word, warm-ups included, and rejection of each process's first `gfx` and `ptx` solo vectors under seed `s ^ 0x40000000`.

The `split:` values for device count, owners and GL context are read back from the created objects. The host checks that the two device handles and compute queue handles differ; `identical_config` follows from the single create info and is not a separate runtime comparison. No device identifier is printed or retained, so sameness of the physical GPU across processes rests on the job's single-GPU allocation and full-UUID `CUDA_VISIBLE_DEVICES`, not on an offline comparison; the offline gate compares names, driver and configuration.

### Cell labels

Per cell and restart, over blocks 2–7, take each arm's median; restarts are never pooled.

- `C = max(dual_gp, dual_pg) / min(gp, pg)`; `Q = max(dual_gp, dual_pg) / (gfx + ptx)`. A restart compresses if `C ≤ 0.80` and `Q ≤ 0.80`.
- **Skew gate:** in each restart and each dual order, at least 5 of 6 rows have `skew_ns < 0.10 × min(gfx, ptx)`.
- **Balance gate:** in each restart, the larger solo median is at most 1.5 times the smaller.

| Cell label | Condition |
| --- | --- |
| **Inconclusive** | either gate fails in any restart |
| **Candidate compression** | 4/4 restarts compress |
| **Criterion not met** | 0/4 |
| **Mixed** | otherwise |

### Comparability

In all four restarts, both `gfx` and `ptx` solo medians must be within a factor 1.10 (inclusive) between B and A, C and A, D and A, and B and D.

## Decision rule

Apply in order; the first match is the verdict.

| Step | Condition | Verdict |
| --- | --- | --- |
| 1 | a global failure, any cell Inconclusive (C included), or any comparability pair fails (C/A included) | **Inconclusive** |
| 2 | A is not Candidate compression | **Inconclusive** (positive control) |
| 3 | B is Candidate compression, whatever D is | **Retained across split** |
| 4 | B Criterion not met and D Candidate compression | **Split-associated loss** |
| 5 | B and D both Criterion not met | **Loss not isolated from device setup** |
| 6 | anything else (B Mixed, or B Criterion not met with D Mixed) | **Unresolved** |

C's label is reported beside the verdict and never changes it, apart from its validity and comparability in step 1.

### Exact claims

Each holds only for this workload, GPU, driver, process layout and job.

- **Retained across split:** with the graphics chain on the first logical device and the embedded PTX on a compute-only queue of a second one, the combined elapsed time met the compression criterion in 4/4 restarts, as in the one-device control. A shared logical device was not necessary for the elapsed-time contrast. It does not show simultaneous execution.
- **Split-associated loss:** the criterion was met with one device (A) and with an idle second device (D) but in no restart when the PTX was submitted on the second device (B). The loss is associated with submitting across the two logical devices; context, channel or scheduling causes are not distinguished.
- **Loss not isolated from device setup:** the criterion was not met with the second device either active or idle, so the loss cannot be attributed to submitting across devices.
- **Unresolved / Inconclusive:** no claim about splitting.
- **C:** states only whether the one-device contrast appeared beside an idle current GL context. It says nothing about GL work overlapping anything.

### Falsification

With steps 1 and 2 passed, "the contrast needs the graphics and compute queues on one logical device" is rejected by step 3. "Splitting the queues across devices is harmless" is rejected, for this setup, by step 4. Step 5 rejects neither: an idle second device already removes the contrast. An Inconclusive or Unresolved verdict falsifies nothing.

### Counterhypotheses and confounds

- **Device index or creation order.** PTX in B always runs on the second device; D creates that device but never submits on it, and no cell swaps the order.
- **Per-device context or channel setup** may make B differ for reasons other than the two queues being on different devices.
- **Idle overhead and clocks.** An idle device or GL context may shift clocks or driver behaviour; clocks are sampled only before and after each process. Solo comparability bounds duration differences, not this.
- **Waiting.** The fixed graphics-then-PTX wait can add host latency to `elapsed_ns`; it is identical in all cells and gates neither submitted side.
- `C` and `Q` are decision thresholds, not confidence bounds; four restarts in one job are not independent sessions.

## Report

Every analysable run (pass or fail) reports, per cell and restart, the absolute arm medians and measured ranges, `C`, `Q`, solo ratio, skew counts and maxima; per cell the minimum, median and maximum of the restart medians; per restart the B/A, C/A, D/A and B/D ratios of every arm; and the exclusions, which are blocks 0–1 only.

## Coverage

Covered: one A100-PCIE-40GB (non-MIG), one driver, one job, one process, one-fragment graphics and a 32-thread PTX chain, both submission orders, 4 restarts × 6 measured blocks per arm and cell.

Not covered: separate processes, separate instances, CUDA runtime or PyTorch, native OpenGL graphics work, larger rasters or MuJoCo/LIBERO rendering, other GPUs or drivers, and memory or bandwidth contention.

## Provenance and method

Code: [`split/`](split/) — `host.cpp`, `build.sh`, `run.py`, `job.sh`, `analyze.py` and tests; it compiles the frozen [`domain/`](domain/) graphics and PTX sources and [`bridge/gl.cpp`](bridge/gl.cpp). No file of E01–E11 is edited. The analyzer reuses the frozen E07 row checks, labels and [`replay.cpp`](domain/replay.cpp) and the E11 per-restart gates.

`job.sh stage NEWDIR 325188b` resolves the abbreviation with `git rev-parse` and records the full base revision and hashes the staged tree (`base-revision`, `manifest.sha256`); one login-node build with CUDA 12.6.2 (`split/build.sha256`); one one-GPU job with a 5 min limit and a 240 s limit on the run. The analyzer is not staged: the operator freezes `split/analyze.py` with its dependencies (`bridge/analyze.py`, `domain/analyze.py`, `domain/run.py`, `queue/analyze.py`, `queue/run.py`, `domain/replay.cpp`, E07's `base.ptx`) separately before submission. Account, user, host, job and device identifiers are not recorded.

```sh
# workstation, no GPU: analyzer and schedule tests (Python 3 and a C++17 compiler)
cd research/split && python3 -B -m unittest test_analyze test_run

# workstation: stage, then transfer NEWDIR privately
bash job.sh stage NEWDIR 325188b

# login node: one build, then one job
cd NEWDIR/split && bash job.sh build
sbatch --account="$ACCOUNT" --partition=debug-nextgen --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --gres=gpu:1 --time=00:05:00 --job-name=e12 --output=job.log job.sh run

# workstation: after fetching the job directory to DIR
cd research/split && bash job.sh sanitize DIR
python3 -B analyze.py DIR/out     # prints and writes DIR/out/summary.json
```

`analyze.py OUTDIR` reads `build.sha256` from `OUTDIR/..` and `manifest.sha256` and `base-revision` from there or one level higher, and compares sources with the local `research/` tree, so run it from the staged sources. An independent raw reduction from the CSVs is mandatory before a verdict is reported.

## Amendments

None.

## Outcomes

Not run.
