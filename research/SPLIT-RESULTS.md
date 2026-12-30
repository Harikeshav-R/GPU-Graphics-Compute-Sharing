# E12 results — the compute-only-route contrast with the two queues on two logical devices

**Verdict: Split-associated loss** (decision step 4 of the [preregistration](SPLIT.md#decision-rule)). The contrast appeared with one logical device (A) and with an idle second device (D), and in no restart when the PTX was submitted on the second device (B).

**Deviation, read before using the verdict.** The frozen independent reducer returned **Inconclusive** on the same data ([`e12.json`](split/independent/e12.json)). It required the two wrong-seed rejection lines in the order graphics, PTX. The preregistration requires both rejections and states no order, and the host prints each at that side's first use; restart 2 runs PTX first, so all four of its processes print them in reverse. The split-associated verdict rests on the frozen primary analyzer, which gives it unchanged, and on a **post-collection** correction of the independent reducer. The frozen reducer and its output are kept as they were.

The preregistered claim, for this workload, GPU, driver, process layout and job only: the loss is **associated with submitting across the two logical devices**. Context, channel and scheduling causes are not distinguished.

[SPLIT.md](SPLIT.md) is kept as submitted, so its status line and "Not run" outcome describe the state before the job. No amendments were made to it.

## Run

One job, one attempt, no retry, on OSC Ascend, 2026-12-30: pre-submission record 05:47:21Z, job 05:47:48Z to 05:48:18Z. A100-PCIE-40GB (MIG disabled), driver 580.95.05, CUDA 12.6 (nvcc V12.6.77), Vulkan loader 1.4.304, RHEL 9.6. All 16 processes exited 0 in the preregistered order with 48 rows each.

## Outcomes

Milliseconds over measured blocks 2–7; ranges are the restart medians over restarts 0–3, which are not pooled.

| Cell | gfx | ptx | gp | pg | dual_gp | dual_pg | Label (restarts compressed) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A one device | 11.58–11.60 | 10.75 | 22.33–22.35 | 22.33–22.36 | 11.59–11.60 | 11.59–11.60 | Candidate compression (4/4) |
| B active split | 11.61–11.74 | 10.89–10.90 | 22.51–22.66 | 22.49–22.58 | 22.79–22.87 | 22.79–22.92 | Criterion not met (0/4) |
| C idle GL context | 11.59–11.61 | 10.75–10.76 | 22.34–22.36 | 22.34–22.36 | 11.59–11.61 | 11.60–11.61 | Candidate compression (4/4) |
| D idle second device | 11.59–11.60 | 10.75–10.76 | 22.33–22.35 | 22.34–22.36 | 11.59–11.60 | 11.60–11.61 | Candidate compression (4/4) |

| Cell | C by restart 0 / 1 / 2 / 3 | Q by restart 0 / 1 / 2 / 3 | Solo larger/smaller | Largest skew |
| --- | --- | --- | --- | --- |
| A | .5190 / .5189 / .5191 / .5192 | .5192 / .5190 / .5191 / .5191 | 1.078–1.079 | 8.5 µs |
| B | 1.0159 / 1.0129 / 1.0159 / 1.0193 | 1.0099 / 1.0125 / 1.0159 / 1.0131 | 1.066–1.078 | 9.6 µs |
| C | .5192 / .5191 / .5192 / .5191 | .5192 / .5191 / .5192 / .5192 | 1.078–1.080 | 8.3 µs |
| D | .5192 / .5192 / .5189 / .5192 | .5191 / .5193 / .5188 / .5190 | 1.079 | 9.5 µs |

| Ratio over restarts | gfx | ptx | dual arms |
| --- | --- | --- | --- |
| B/A | 1.002–1.014 | 1.013–1.014 | 1.965–1.975 |
| B/D | 1.001–1.012 | 1.013–1.014 | 1.964–1.977 |
| C/A | 0.999–1.002 | 0.999–1.001 | 0.999–1.001 |
| D/A | 0.999–1.002 | 1.000–1.001 | 0.999–1.001 |

Per-restart medians, measured ranges and every arm's cross-cell ratio are in [`e12-summary.json`](split/data/e12-summary.json).

**Idle controls.** D shows that creating a second device with the same module and objects, and never submitting on it, left the contrast in place. C shows the one-device contrast beside an idle, current surfaceless EGL GL context after one `glFinish` with no draw; it says nothing about active GL work and never changes the verdict.

## Gates

| Check | Result |
| --- | --- |
| Skew | 6/6 rows in every cell, restart and dual order; limit about 1.07 ms |
| Balance | every solo ratio within 1.5 |
| Comparability, limit 1.10 | B/A, C/A, D/A and B/D solos all within 1.015 |
| Positive control | A Candidate compression |
| Offline replay | 768 rows, 21120 words exact, warm-ups included |
| Wrong-seed rejection | each side exactly once in each of 16 host logs; offline rejection of 32 vectors |
| Code identity | `base.ptx` equals E07's; SPIR-V equals the frozen pair |

## Analyses and verification

| Analysis | Status | Verdict |
| --- | --- | --- |
| [`analyze.py`](split/analyze.py), frozen before submission | primary | Split-associated loss, no global failure |
| [`independent/reduce.py`](split/independent/reduce.py), frozen before submission | preserved | **Inconclusive**: 4 problems, all the wrong-seed line order in restart 2 |
| [`e12.orderfix.json`](split/independent/e12.orderfix.json) | post-collection diagnostic; does not by itself show that exactly-once was still checked | Split-associated loss |
| [`postcollection.patch`](split/independent/postcollection.patch) applied to a copy, output [`e12.corrected.json`](split/independent/e12.corrected.json) | post-collection correction | Split-associated loss, 0 problems |

The patch changes one predicate, to exactly one rejection per side in either order, and adds tests that accept swapped order and reject missing or duplicated lines. Every other check is as frozen.

Counts:

- Evidence `SHA256SUMS`: 53/53 files. Independent hash lists: 9/9 (frozen) and 10/10 (post-collection).
- Staged `manifest.sha256`: 19 entries; frozen analysis list 27, independent list 4; `build.sha256` 9, all matched against the private build copy by a separate reviewer.
- Tests: 24 analyzer and runner plus 14 reducer (38) on the frozen code; 16 on the patched reducer.
- Corrected reduction against the primary summary ([`compare.json`](split/independent/compare.json)): 614 fields, 0 mismatches. Replay counts, warm-up outliers and provenance are not summary fields.
- A further reviewer recomputed the cells from the CSVs and reached the same labels.

The primary analyzer, the three reductions and the comparison were repeated from the retained evidence with the commands below, and each output was byte-identical to the stored file.

## Warm-up anomalies

Warm-up blocks 0–1 are excluded as preregistered; there are no other exclusions. The corrected reduction lists six block-0 `dual_pg` outliers: restarts 0 and 2 of A, C and D, at 32.21 ms (restart 0, A) and 22.35–22.49 ms (the other five), against about 11.6 ms measured. The primary summary's anomaly list is empty and does not cover them. No cause was established.

The first pre-process clock sample (restart 0, A) showed SM 795 MHz; the other 31 endpoint samples showed 1410 MHz, all with memory at 1215 MHz. Clocks were unlocked and not sampled during runs.

## Limitations

- One GPU, driver, job and process layout; one-fragment graphics and a 32-thread PTX chain. Four restarts are not independent sessions; `C` and `Q` are thresholds, not confidence bounds.
- PTX in B always runs on the second-created device. There is no cell with the owners reversed, and none with both queues on the second device, so device index or creation order and per-device context or channel setup remain possible explanations.
- [Inference] Time slicing between the two devices' contexts would fit B's near-serial dual times. Nothing here shows it.
- C does not test an active GL client, so E12 does not explain [E11](BRIDGE-RESULTS.md)'s result beside native GL.
- Elapsed time only: no instruction overlap, SM occupancy, partitioning, exclusion, native OpenGL overlap, CUDA runtime or PyTorch behaviour, or LIBERO/RLinf throughput.

## Provenance

Retained under [`split/data/e12-attempt1/`](split/data/e12-attempt1/): CSVs and stderr, `status.json`, `provenance.json`, PTX, SASS, logs, hash manifests, `commands.txt`, `presubmit.txt`, the submitted preregistration (same digest as `SPLIT.md`) and the frozen source, analysis and independent archives. The primary summary is [`split/data/e12-summary.json`](split/data/e12-summary.json), beside its digest.

- **Revision.** Base `325188b603df1dbbfadfbe87f49fd6fa4f3ff5d6` plus the then-untracked `research/SPLIT.md` and `research/split/`. Source identity rests on `manifest.sha256` and `build.sha256`, not on a commit.
- **Sanitizing.** Node, working-directory and environment keys are dropped from `provenance.json`; no account, user, host, job or device identifier is retained. Archive member owners and gzip header timestamps are zeroed; member modification times are retained.
- **Binaries.** `host` and `base.cubin` are not in the repository; they are in a private OSC build copy and a volatile local copy. Access is recorded in the untracked, owner-only `.git/e12-private/build-evidence-pointer.txt`, which does not travel with a clone and must not be shared.

## Reproduction

Offline, no GPU (Python 3 and C/C++ compilers), from the repository root. Nothing below writes into the retained evidence.

```sh
export PYTHONDONTWRITEBYTECODE=1
R=$PWD; T=$(mktemp -d)

(cd research/split && python3 -m unittest test_analyze test_run)
(cd research/split/independent && python3 -m unittest test_reduce \
  && shasum -a 256 -c SHA256SUMS postcollection.SHA256SUMS)
(cd research/split/data/e12-attempt1 && shasum -a 256 -c SHA256SUMS)

# primary: analyze.py writes summary.json into OUTDIR, so use a copy
cp -R research/split/data/e12-attempt1 "$T/evidence"
python3 research/split/analyze.py "$T/evidence/out"
shasum -a 256 "$T/evidence/out/summary.json" research/split/data/e12-summary.json

# frozen independent reducer: Inconclusive
python3 research/split/independent/reduce.py research/split/data/e12-attempt1/out \
  --source research -o "$T/frozen.json"
shasum -a 256 "$T/frozen.json" research/split/independent/e12.json

# post-collection correction, on a copy
for f in research/split/independent/{reduce,test_reduce}.py \
         research/bridge/independent/{reduce.py,oracle.c}; do
  mkdir -p "$T/${f%/*}"; cp "$f" "$T/$f"
done
(cd "$T" && patch -p1 -i "$R/research/split/independent/postcollection.patch")
(cd "$T/research/split/independent" && python3 -m unittest test_reduce \
  && python3 reduce.py "$R/research/split/data/e12-attempt1/out" \
     --source "$R/research" -o "$T/corrected.json")
shasum -a 256 "$T/corrected.json" research/split/independent/e12.corrected.json

python3 research/split/independent/compare.py "$T/corrected.json" \
  research/split/data/e12-summary.json research/split/data/e12-attempt1/out -o "$T/compare.json"
shasum -a 256 "$T/compare.json" research/split/independent/compare.json
```

Each digest pair should be identical. A new GPU run uses the staging, build and single-job commands in [SPLIT.md](SPLIT.md#provenance-and-method); the submitted form is in [`commands.txt`](split/data/e12-attempt1/commands.txt). It would be a new attempt, not a replacement for this one.

## Next

[E13](PLAN.md#next-direction-after-e12), a feasibility gate only: can an application-owned, Zink-translated desktop GL renderer give embedded PTX a compute-only queue on the same `VkDevice`?
