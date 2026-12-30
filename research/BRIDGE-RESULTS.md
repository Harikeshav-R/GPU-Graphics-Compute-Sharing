# E11 results — the compute-only-route contrast beside native OpenGL

**Verdict: No transfer under test** (decision step 5 of the frozen [preregistration](BRIDGE.md)). Beside the native EGL OpenGL client, neither the embedded compute-only route nor native CUDA met the compression criterion, although the Vulkan contrast reproduced in the same job. This does **not** show that GL and compute cannot progress jointly, and it identifies no cause.

[BRIDGE.md](BRIDGE.md) is kept as submitted, so its status line and "Not run" outcome describe the state before the job. No amendments were made.

## Run

One job, one attempt, no retry, submitted 2026-12-30T05:31:13Z on OSC Ascend: A100-PCIE-40GB (MIG disabled), driver 580.95.05, CUDA 12.6 (nvcc V12.6.77), RHEL 9.6. All 16 processes exited 0 in the preregistered order with 48 rows each. No global failure; every cell passed its gates.

## Outcomes

Milliseconds over measured blocks 2–7; ranges are over restarts 0–3, which are not pooled.

| Cell | gfx | ptx | gp | pg | dual_gp | dual_pg | Label (restarts compressed) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A Vulkan + embedded PTX | 11.564–11.566 | 10.727–10.729 | 22.287–22.292 | 22.289–22.293 | 11.562–11.565 | 11.566–11.569 | Candidate compression (4/4) |
| B Vulkan + native CUDA | 11.693–11.695 | 10.704–10.853 | 22.727–22.873 | 22.398–22.400 | 22.809–22.875 | 22.894–23.047 | Criterion not met (0/4) |
| C GL + embedded PTX | 11.550 | 10.878–10.880 | 22.727–22.731 | 22.582–22.585 | 22.725–22.726 | 22.857–22.859 | Criterion not met (0/4) |
| D GL + native CUDA | 11.550 | 10.852–10.854 | 22.728–22.730 | 22.552–22.554 | 22.726–22.727 | 23.046–23.049 | Criterion not met (0/4) |

| Cell | C by restart 0 / 1 / 2 / 3 | Q by restart 0 / 1 / 2 / 3 | Solo larger/smaller |
| --- | --- | --- | --- |
| A | .5190 / .5190 / .5189 / .5189 | .5190 / .5189 / .5188 / .5188 | 1.078 |
| B | 1.0224 / 1.0221 / 1.0222 / 1.0289 | 1.0225 / 1.0188 / 1.0155 / 1.0290 | 1.078–1.093 |
| C | 1.0121 / 1.0122 / 1.0121 / 1.0122 | 1.0191 / 1.0191 / 1.0191 / 1.0192 | 1.062 |
| D | 1.0220 / 1.0219 / 1.0219 / 1.0219 | 1.0288 / 1.0288 / 1.0287 / 1.0289 | 1.064 |

A and B match [E07](DOMAIN.md#e07-only-the-compute-only-route-compresses): compute-route `C` 0.5189 there and 0.5189–0.5190 here; native 1.0223–1.0289 there and 1.0221–1.0289 here.

## Gates and controls

| Check | Result |
| --- | --- |
| Skew | 6/6 rows in every cell, restart and dual order; largest 54 µs against a limit of about 1.07 ms |
| Balance | every solo ratio within 1.5 |
| Comparability: route, limit 1.10 | Vulkan solos within 1.012, GL within 1.003 |
| Comparability: embedded route across clients, limit 1.25 | GL over Vulkan 0.999 (gfx), 1.014 (ptx) |
| Positive control | A Candidate compression, B Criterion not met |
| Offline replay | all 768 rows exact: 640 graphics words, 20480 PTX lane words |
| Wrong-seed rejection | every process in the host; all 32 vectors offline |
| Device identity | host UUID gates passed, including EGL and GL in C and D |
| Code identity | `base.ptx` equals E07's; SASS matched too |

An [independent raw reduction](bridge/independent/reduce.py) from the CSVs gave the same verdict; its [field comparison](bridge/independent/compare.json) with the primary summary covers 332 fields with 0 mismatches. Replay counts, wrong-seed controls and provenance hashes are not summary fields and were not cross-compared. A separate reviewer recomputed the cell medians and reached the same verdict.

## Warm-up anomalies

Warm-up blocks 0–1 are excluded as preregistered and change no value.

- `restart0/vk-compute` (cell A, first process of the job): several warm-up solo and serial arms ran at about 1.36 times their measured medians, and one block-0 `dual_pg` took 30.35 ms against about 11.6 ms measured.
- `restart2/vk-compute` (cell A): one block-0 `dual_pg` took 22.29 ms.

The first process started with the SM clock sampled at 210 MHz. [Inference] A clock ramp may explain part of its slow warm-up; clocks were not sampled during runs, and it does not explain the `restart2` row. The primary summary's empty anomaly list does not cover warm-up rows.

## Interpretation and limitations

- Neither route gained elapsed time beside this GL client, on one GPU, driver and job. Time slicing and concurrent execution with no elapsed-time gain both remain possible.
- GL differs from Vulkan in compiler, submission, wait path and in adding a second API context. These are confounded; see [residual confounds](BRIDGE.md#residual-confounds).
- Skew shows when submission returned, not when the GPU started. No device timestamps or in-run clocks were collected.
- `C` and `Q` are decision thresholds, not confidence bounds.
- The E07 attempt predates later clock-sampling (E06b) additions to `domain/host.cpp` and `run.py`, so A and B repeat the contrast rather than the identical program.
- Not verifiable from the local record: that the GPU was the one E07 used (identifiers are not recorded), and that only one job was submitted.
- Nothing here establishes instruction overlap, SM co-residency, partitioning, native-path support or LIBERO/RLinf throughput.

## Provenance

Retained under [`bridge/data/e11-attempt1/`](bridge/data/e11-attempt1/): CSVs and stderr, `summary.json`, `status.json`, `provenance.json`, PTX, SASS, logs, hash manifests, the submitted preregistration and the frozen source, analysis and independent archives.

- **Revision.** The workstation tree was base `7132eed` plus the then-untracked `research/BRIDGE.md` and `research/bridge/`. The staged copy on the node had no git, so both on-node revision captures exited 128. Source identity rests on `manifest.sha256` and `build.sha256`, not on a commit.
- **Archive repack.** The three `.tar.gz` files carried the workstation user name in tar headers. After collection they were repacked with owner and pax fields cleared and the gzip header reset; member names, types, modes, whole-second mtimes and contents were verified unchanged. [`presubmit.txt`](bridge/data/e11-attempt1/presubmit.txt) keeps the pre-submission digests beside the new ones.
- **One digest updated after collection.** In [`bridge/independent/SHA256SUMS`](bridge/independent/SHA256SUMS), only the line for the evidence `SHA256SUMS` changed: `6b53290aa3125b6611ac9f8f7c613fd9acd94ee765d2ea3c55c9c508f4a0242a` to `920d7b2eaaaf8bcae34e39fe4f5b2e4a679a30f105ec6580b3549236b3f93b8b`. The old list could not be reconstructed: undoing the repack digests alone does not give the old value, so this record does not show that the repack is its only difference. Afterwards both independent lists, the evidence, results, independent, analysis and source manifests all verified, as did the five retained `build.sha256` entries (the other five are binaries or outputs not kept locally). A repeated reduction was byte-identical to `e11.json`, and the comparison again gave 332 fields with 0 mismatches.
- **Binaries.** `host`, `base.cubin`, `host.gen.cpp`, the original `out/` and `job.log` remain in a private OSC build directory; binary hashes cannot be recomputed locally. Retrieval paths are in the untracked, owner-only `.git/e11-private/build-evidence-pointer.txt`, which does not travel with a clone.

## Reproduction

Offline, no GPU (Python 3 and C/C++ compilers). `analyze.py` writes `summary.json` into the directory it is given, so work on a copy to leave the retained evidence untouched:

```sh
cd research/bridge
python3 -B -m unittest test_analyze test_run
(cd data/e11-attempt1 && shasum -a 256 -c SHA256SUMS)

work=$(mktemp -d)
cp -R data/e11-attempt1 "$work/evidence"
# both were added after the original independent reduction
rm "$work/evidence/out/summary.json" "$work/evidence/results.sha256"
python3 -B independent/reduce.py "$work/evidence/out" -o "$work/independent.json"
shasum -a 256 "$work/independent.json" independent/e11.json
python3 -B analyze.py "$work/evidence/out"
python3 -B independent/compare.py "$work/independent.json" "$work/evidence/out/summary.json"
```

The two digests should be identical. Run on the retained directory as it stands, the reduction differs from `e11.json` only in `evidence_checks.not_in_SHA256SUMS`, which then lists `out/summary.json` and `results.sha256`; no timing or decision field changes.

A new GPU run uses the staging, build and single-job commands in [BRIDGE.md](BRIDGE.md#commands); the submitted form is in [`commands.txt`](bridge/data/e11-attempt1/commands.txt). It would be a new attempt, not a replacement for this one.

## Next

[E12](PLAN.md#next-direction-after-e11), planned: does splitting the two sides across Vulkan logical devices lose the compression? No further GL tuning.
