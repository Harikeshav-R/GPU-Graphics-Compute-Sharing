# E09/E09b — balanced pressure, graphics completion path and shared-memory reservation

**Preregistration, written 2026-12-30T01:43Z, before any E09 or E09b collection.** Outcomes and reproducibility evidence are recorded below. Base revision `baebe87`; frozen source snapshot and submission records are under `research/pressure/data/`. Follows [E08](DOMAIN.md#e08-criterion-not-met-in-all-four-conditions), whose records and frozen sources stay unchanged. After collection, decision rules do not change.

## Questions and hypotheses

E08 did not compress in any condition, but its sides were unbalanced (in `wide compute`, graphics was about 0.80 of the solo sum) and its graphics arm timed the clear, render, transition and copy together. [Inference] The hypotheses are expectations, not established behaviour.

| Question | Hypothesis | What would count against it |
| --- | --- | --- |
| E09: with solo durations matched, do wider workloads compress on the compute-only route? | At least one cell is a Candidate compression. | No eligible cell compresses. Ineligible cells count neither way. |
| E09: does moving readback work out of the timed draw shorten the slower dual arm? | `deferred` or `transition` is a material improvement over `inline` in some width/block pair. | Every comparable pair is Not material. |
| E09b: does a 48 KiB per-block shared-memory reservation on a large PTX grid shorten end-to-end dual time? | Exploratory: a material benefit at some width. | Not material at both widths. |

## Design

Workload: graphics is a full-screen pass at width 64 or 256 (`R32_UINT`, uniform per-fragment chain, `domain/wide.frag`) on graphics-family queue 0. PTX is `domain/wide.cu` (`blocks` × 256 threads) on the compute-only family queue through `VK_NV_cuda_kernel_launch`. One A100 (compute capability 8.0), one process per restart.

| Path | Draw command buffer | Readback command buffer (same queue, submitted after the timed waits) |
| --- | --- | --- |
| `inline` | render, layout transition, copy, host barrier | none |
| `transition` | render, layout transition | copy, host barrier |
| `deferred` | render | layout transition, copy, host barrier |

- `elapsed_ns`: from before the first submission to completion of the draw and PTX work. `ready_ns`: also includes the readback submission and wait; it equals `elapsed_ns` for `inline` and PTX-only arms.
- Arms are E04's six: `gfx`, `ptx`, forced serial `gp` and `pg`, and `dual_gp` and `dual_pg`.

| Study | Cells | Count |
| --- | --- | --- |
| `e09` | width {64, 256} × blocks {1, 16, 256} × path {inline, transition, deferred}, shared 0; plus reference cells (256, 16, inline) and (256, 256, inline) at 65536/65536 rounds | 18 + 2 |
| `e09b` | width {64, 256} × blocks 1024 × deferred × shared {0, 49152} | 4 |

### Process order and calibration

Per study: one pilot process, then restarts 0–3; one attempt, stop at first failure. Every process opens with 24 excluded conditioning rows (alternating `gfx`/`ptx`, width 256, 256 blocks, 65536 rounds, `deferred`).

The pilot runs 7 solo `deferred` rows per width and per block level and discards the first 2. Rounds are locked once to target 3 ms from the median, clamped to [4096, 1048576]; there is no retuning. Graphics rounds are locked per width and PTX rounds per block count, calibrated with shared 0, and shared by all paths and both reservation sizes.

Each restart runs blocks 0–7 (0–1 warm-up, 2–7 measured). Cell order is shuffled per block, then arm order within each cell; a cell's six arms are contiguous. Arm seeds follow E04 and are shared by all cells in a block. Seeds, shuffle stream and file formats are fixed in [`run.py`](pressure/run.py). Reference rows carry labels 8–15.

## Estimands and decision rules

All values are per cell and restart: each arm's median over the 6 measured rows. Restarts are never pooled. On `elapsed_ns`:

- slow dual = max of the `dual_gp` and `dual_pg` medians; fast serial = min of the `gp` and `pg` medians.
- `C` = slow dual / fast serial; `Q` = slow dual / (`gfx` median + `ptx` median).

`C` and `Q` recomputed on `ready_ns` are descriptive end-to-end values only.

**Cell eligibility, per restart:** both solo `elapsed_ns` medians in [2.4, 3.6] ms inclusive; larger/smaller ≤ 1.25; and in each dual order at least 5 of 6 rows have `skew_ns` below 10% of the shorter solo median.

**Cell verdict** (reference cells are descriptive and get none):

| Verdict | Condition |
| --- | --- |
| **Inconclusive** | global failure, or any of the 4 restarts ineligible |
| **Candidate compression** | `C` ≤ 0.80 and `Q` ≤ 0.80 in all 4 restarts |
| **Criterion not met** | that holds in 0 of 4 restarts |
| **Mixed** | otherwise |

**E09 path comparisons.** Within each width/block pair, `transition` and `deferred` are each compared with `inline`: slow dual ratio per restart, separately for `elapsed_ns` and `ready_ns`, each with its own verdict. **Inconclusive** unless both cells are eligible in all 4 restarts; **Material improvement** if the ratio is ≤ 0.90 in all 4; else **Not material**.

**E09b reservation, per width.** **Inconclusive** unless the shared-0 cell is eligible in all 4 restarts and the 49152 cell passes the skew rule in all 4. The 49152 cell is deliberately not gated on solo balance, since a solo slowdown is part of the effect. **Material benefit** if slow-dual `ready_ns` (49152) / (0) ≤ 0.90 in all 4 restarts; else **Not material**. Also report the solo PTX penalty (`ptx` `elapsed_ns` median, 49152 / 0) and `C`/`Q`. The 49152 cell's own compression verdict still follows the cell rule above.

**Global validity.** Any failure makes the whole study Inconclusive: complete status with 5 processes, exit 0 and argv `./host`; non-MIG clock snapshots; CSV and stderr hashes; stderr gates; provenance protocol and hashes; lock hashes equal to provenance; locked rounds recomputed from pilot rows; exact schedule; full checked counts; and CPU replay of every retained word. The host checks all output words; only the first 256 per active side are retained for replay.

## Relation to E08

The reference cells repeat E08's grid sizes and rounds with the `inline` path, to show how this build behaves at E08's settings. They are descriptive: E09 has a different binary, schedule and conditioning, so they neither replicate nor revise E08, whose verdicts stand.

## Limitations

- **No spatial claim.** Compression is an elapsed-time result. It does not show simultaneous instruction issue, SM co-residency or partitioning; fine-grained time slicing or clock changes could affect it.
- **Controls are limited.** Forced serial arms include a host round trip between sides and are a timing reference, not a test that rejects switching. There is no progress or occupancy detector. Wrong-seed rejection and output replay test correctness, not concurrency.
- **Paths change more than a barrier.** `transition` and `deferred` move barriers and the copy between command buffers, add a separate submission and fence wait that enters `ready_ns`, and leave the copy outside `elapsed_ns`. In dual arms the readback runs only after both sides finish, so it cannot overlap PTX. No difference can be attributed to the layout transition or any barrier alone. `elapsed_ns` ratios against `inline` compare different timed work; `ready_ns` compares the same total work with different submission structure.
- **Calibration uses one path.** `inline` adds readback work to the graphics side of the timed interval, so its eligibility can differ from `deferred`, which can make comparisons Inconclusive.
- **Reservation is not partitioning.** `sharedMemBytes` = 49152 is a fixed per-block dynamic shared-memory request, not measured occupancy. Actual residency/occupancy was not observed; the request's realized effect and its effect on graphics placement are unknown. No occupancy change, spatial sharing, or partitioning is established. 49152 is the largest request without a CUDA opt-in, which this extension path does not offer ([`ptx.cpp`](pressure/ptx.cpp)).
- **Clocks and DVFS.** Clocks are not locked. SM clock, power and temperature are recorded only before and after each process, not during trials. E08 endpoint SM clocks ranged from 915 to 1410 MHz. Conditioning, shuffling and per-restart ratios reduce but do not remove ramp and load-dependent frequency effects, including different clocks in solo and dual arms.
- **Scope and statistics.** One GPU and driver, one job per study, 4 restarts of 6 rows per cell. Thresholds are decision rules, not confidence bounds, and there is no multiple-comparison correction across cells or comparisons. The raster pass is not LIBERO, CUDA-runtime, PyTorch, OpenGL or RLinf.

## E09 and E09b outcomes and reproducibility

**Collection:** E09 submitted 2026-12-30T01:47:01Z; E09b submitted 2026-12-30T01:49:20Z. Each was one authorized job, completed within its five-minute limit, with exit 0; no retry. Both used base revision `baebe87` and the frozen source/build snapshot recorded in each attempt directory. Primary analysis and independently generated analysis agree exactly after canonicalization. Both global-validity checks passed with no problems; each verified 27 manifest entries and five process results. Replay verified E09: 6,555 sides / 1,678,080 words / 1,275 chains; E09b: 1,421 / 363,776 / 621. There were **70/72 eligible non-reference cell-restarts** in E09 (18 non-reference cells × 4 restarts; the two reference cells are excluded).

### E09 cell results

Across the 18 non-reference cells, outcomes are 10 Candidate compression, 5 Criterion not met, 1 Mixed, and 2 Inconclusive. Per-cell `C` and `Q` ranges below are across the four restarts, using `elapsed_ns`; `C` is slow-dual / fast-serial and `Q` is slow-dual / sum of solos. `I` denotes the number of ineligible restarts.

| Width | Blocks | Path | Verdict | C range | Q range | I |
| ---: | ---: | --- | --- | ---: | ---: | ---: |
| 64 | 1 | inline | Candidate compression | 0.500–0.564 | 0.498–0.563 | 0 |
| 64 | 1 | transition | Candidate compression | 0.500–0.527 | 0.497–0.527 | 0 |
| 64 | 1 | deferred | Candidate compression | 0.500–0.501 | 0.500–0.501 | 0 |
| 64 | 16 | inline | Candidate compression | 0.501–0.532 | 0.493–0.531 | 0 |
| 64 | 16 | transition | Candidate compression | 0.507–0.541 | 0.508–0.541 | 0 |
| 64 | 16 | deferred | Candidate compression | 0.500–0.514 | 0.498–0.514 | 0 |
| 64 | 256 | inline | Criterion not met | 1.047–1.077 | 1.047–1.074 | 0 |
| 64 | 256 | transition | Criterion not met | 1.047–1.049 | 1.043–1.053 | 0 |
| 64 | 256 | deferred | Criterion not met | 1.048–1.083 | 1.046–1.082 | 0 |
| 256 | 1 | inline | Inconclusive | 0.535–0.568 | 0.524–0.556 | 1 |
| 256 | 1 | transition | Candidate compression | 0.523–0.553 | 0.529–0.541 | 0 |
| 256 | 1 | deferred | Candidate compression | 0.528–0.545 | 0.529–0.550 | 0 |
| 256 | 16 | inline | Mixed | 0.772–0.826 | 0.759–0.814 | 0 |
| 256 | 16 | transition | Candidate compression | 0.772–0.787 | 0.760–0.786 | 0 |
| 256 | 16 | deferred | Candidate compression | 0.773–0.798 | 0.772–0.787 | 0 |
| 256 | 256 | inline | Criterion not met | 1.030–1.044 | 1.005–1.069 | 0 |
| 256 | 256 | transition | Criterion not met | 1.002–1.046 | 1.026–1.101 | 0 |
| 256 | 256 | deferred | Inconclusive | 1.047–1.165 | 1.025–1.152 | 1 |

For the width-256/block-16/inline Mixed cell, two restarts missed the Candidate threshold: one had `C=0.826454` and `Q=0.814…`; another had `C=0.800282`, just above the inclusive `0.80` cutoff. The other two met both C and Q thresholds. The two Inconclusive cells are width 256/block 1/inline and width 256/block 256/deferred.

### E09 path comparisons

For each path comparison, ratios are slow-dual candidate path / inline, per restart. There are 12 comparisons (two paths × six width/block pairs); for both `elapsed_ns` and `ready_ns`, 9 are Not material and 3 Inconclusive. Across all ratios, `elapsed_ns` ranges 0.901–1.132 and `ready_ns` ranges 0.913–1.141. No path comparison is a Material improvement. These metrics are intentionally distinct: `elapsed_ns` excludes deferred readback work, while `ready_ns` includes the later readback submission/wait; inline has no separate readback wait. Therefore a difference in elapsed-time ratios does not establish reduced end-to-end time, and ready-time ratios reflect submission structure as well as work placement.

### E09b reservation results

All 16 reservation-cell restarts pass the skew rule; eligibility is 11/16. The shared-0 comparator is eligible in 3/4 restarts at width 64 and 2/4 at width 256. Thus **both width-level reservation decisions are Inconclusive**, because the preregistered baseline eligibility gate fails. The width-256 ready-time ratios (49152 / 0), in restart order, are 0.848, 0.864, 0.832, 0.852 (range 0.832–0.864); width 64 ratios are 1.027, 0.950, 1.000, 0.957 (range 0.950–1.027). These are descriptive only and do not override eligibility. They are ready-time results; the reservation decision is not based on `elapsed_ns`. Separately, slow-dual `elapsed_ns` ratios (49152 / 0) range 0.950–1.027 at width 64 and 0.831–0.863 at width 256; these are not the preregistered end-to-end outcome. Solo PTX `elapsed_ns` ratios (49152 / 0) range 0.990–1.075 and 0.926–1.000, respectively. Per-cell elapsed-time C/Q ranges:

| Width | Shared bytes | Cell verdict | C range | Q range | Eligible restarts |
| ---: | ---: | --- | ---: | ---: | ---: |
| 64 | 0 | Inconclusive | 0.876–0.886 | 0.852–0.883 | 3/4 |
| 64 | 49152 | Inconclusive | 0.840–0.863 | 0.845–0.863 | 3/4 |
| 256 | 0 | Inconclusive | 1.110–1.148 | 1.057–1.113 | 2/4 |
| 256 | 49152 | Inconclusive | 0.957–1.018 | 0.932–0.991 | 3/4 |

No E09b material-benefit verdict can be made. The apparent width-256 signal is exploratory and cannot establish a reservation benefit; solo PTX changes, eligibility failures, clock variation, and non-observed occupancy remain relevant.

### Evidence and reproduction

- Frozen inputs and job details: [`e09-attempt1`](pressure/data/e09-attempt1/) and [`e09b-attempt1`](pressure/data/e09b-attempt1/), including `source.tar.gz`, `manifest.sha256`, `presubmit.txt`, `PRESSURE.submitted.md`, `commands.txt`, `job.log`, raw `out/pilot.csv` and `out/restart*.csv`, stderr/status/provenance, top-level `SHA256SUMS`, and top-level `analysis.sha256`.
- Primary summaries: `pressure/data/e09-attempt1/out/summary.json` and corresponding E09b file. Independent results: [`e09-independent.json`](pressure/independent/e09-independent.json), [`e09b-independent.json`](pressure/independent/e09b-independent.json); independent file checksums are in [`independent/SHA256SUMS`](pressure/independent/SHA256SUMS).
- Reproduce the primary analysis from the repository root with `python3 research/pressure/analyze.py research/pressure/data/<attempt>/out`, substituting `e09-attempt1` or `e09b-attempt1`. Verify checksums from within each attempt directory with `cd research/pressure/data/<attempt> && sha256sum -c SHA256SUMS && sha256sum -c analysis.sha256`; `commands.txt` records staging and submission invocation. The primary analyzer includes replay. The independent reducer, `python3 research/pressure/independent/reduce.py`, consumes the retained raw CSVs and frozen protocol, not primary summaries, and its results are in `pressure/independent/`.
- Caveats: only four technical restarts per study from one job on one A100/driver; endpoints of clocks are recorded, clocks were not locked or continuously measured. The 49152-byte value is a fixed request, not an observation of achieved occupancy. These outcomes neither prove spatial co-execution nor resource partitioning, and do not identify a causal scheduling mechanism.

⸻

## E09c preregistration

**Written 2026-12-30, before E09c collection.** E09c is a separate, fresh-pilot replication of E09b, using the existing E09b harness and unchanged decision rules. It does not modify, pool with, or reinterpret E09b. No E09c collection has occurred at preregistration.

- **Scope:** exactly one target width, 256, and its width-64 comparator; both use blocks 1024, path `deferred`, and shared-memory reservation 0 versus 49152. No other widths, block counts, paths, or reservation values.
- **Pilot and execution:** run a new E09c pilot, then the same E09b process/restart protocol and calibration, with four restarts, one attempt per process, and stop at the first failure. Do not reuse E09b pilot data or locks. The E09b harness remains unmodified.
- **Analysis:** apply E09b eligibility, global-validity, and decision criteria exactly as preregistered above, independently per width. Apply decisions only to ready-time ratios and eligibility under those existing rules. Do not pool E09b and E09c or pool restarts. No retry, replacement run, or further E09c run is allowed regardless of outcome.
- **Interpretation:** E09c's width-256 result is primary; width 64 is a reported comparator. The first apparent signal, the E09b width-256 ratio range 0.832–0.864, is exploratory and does not change criteria, qualify as a decision, or justify pooling.

Only the E09b decision rule applies: for each width, inconclusive unless the shared-0 cell is eligible in all four restarts and the 49152 cell passes the skew rule in all four; otherwise material benefit iff the slow-dual `ready_ns` ratio (49152 / 0) is ≤ 0.90 in all four restarts, else not material.

### E09c outcome

E09c is the logical study name; the frozen E09b harness and its output label (`study: e09b`) were retained exactly as preregistered. One fresh-pilot attempt was submitted 2026-12-30T01:58:10Z, completed within its five-minute limit with five processes exiting 0, and no retry. The independent analysis reports global validity with no problems, 27 manifest entries, and replay of 1,421 sides / 363,776 words / 621 chains. All four restart skew gates pass in both cells.

Both widths are **Inconclusive** under the preregistered rule. Width 256 is primary: the shared-0 baseline is eligible in **1/4** restarts, so the required baseline eligibility gate fails. Its 49152 cell has 0/4 eligible by the cell rule, though its skew gates pass. Width 64 comparator baseline eligibility is **3/4**, also failing the gate; the 49152 cell is eligible 3/4. Per-restart ready-time slow-dual ratios (49152 / 0) are:

| Width | Ratios, restart 0–3 | Range | Baseline eligible | Reservation-cell skew pass |
| ---: | --- | ---: | ---: | ---: |
| 256 (primary) | 0.817, 0.845, 0.819, 0.841 | 0.817–0.845 | 1/4 | 4/4 |
| 64 (comparator) | 0.944, 0.956, 0.959, 0.942 | 0.942–0.959 | 3/4 | 4/4 |

These ratios point in the same descriptive direction as E09b's exploratory width-256 range (0.832–0.864), but do not qualify as a decision. E09b and E09c are separate studies: no pooling of studies or restarts, no causal conclusion, and no material-benefit verdict. E09c pilot calibration locked new rounds (gfx 226912/59155 for widths 64/256; PTX 38568 for blocks 1024), so the workload differed from E09b.

### E09c evidence and reproduction

- Frozen submission and source/build evidence: [`e09c-attempt1`](pressure/data/e09c-attempt1/) includes `source.tar.gz`, `manifest.sha256`, `presubmit.txt`, `PRESSURE.submitted.md`, `commands.txt`, `job.log`, raw pilot/restart CSVs and stderr, status/provenance, `SHA256SUMS`, and top-level `analysis.sha256`. `presubmit.txt` records base revision `baebe8709395696d111bc65a2747c12ad5515db1`; the submission timestamp is in `commands.txt`.
- Primary summary: `pressure/data/e09c-attempt1/out/summary.json`. Independent replay/analysis: [`e09c.json`](pressure/independent/e09c.json), checksum-listed in [`independent/SHA256SUMS`](pressure/independent/SHA256SUMS). To reproduce, from repository root run `python3 research/pressure/analyze.py research/pressure/data/e09c-attempt1/out`. For checksum verification, from `research/pressure/data/e09c-attempt1/` run `sha256sum -c SHA256SUMS && sha256sum -c analysis.sha256`. The independent reducer can be rerun with `python3 research/pressure/independent/reduce.py` from the repository's `research/pressure/` directory; it consumes frozen raw evidence, not primary summaries.
- Limitations are those above: one A100/driver and one job, four technical restarts, unlocked clocks sampled only at process endpoints, and no observed occupancy. A fixed 49152-byte per-block request is not measured residency or proof of spatial sharing/partitioning. The directional ratios do not establish causality or simultaneous instruction execution.

⸻

## Amendments

2026-12-30T01:43Z, before any collection; clarifications only, no design or threshold change:

- **Arithmetic.** A median of 6 is the mean of the two middle values, unrounded. Ratios are compared without rounding. The `C`, `Q`, path (≤ 0.90), E09b (≤ 0.90), balance (≤ 1.25) and [2400000, 3600000] ns limits are inclusive. Skew is strict: `10 × skew_ns <` the smaller of that restart and cell's `gfx` and `ptx` `elapsed_ns` medians.
- **stderr gates**, required in every process: `host: uuid_match=1`; `host: backend=embedded launch=VK_NV_cuda_kernel_launch module=wide.ptx function=chain output=host_coherent wait=fence`; `host: chosen gfx_family=A gfx_index=0 ptx_family=B ptx_index=0 priority=1.0` with `A ≠ B`; `host: wrong_seed_rejected side=gfx` and `side=ptx`. Forbidden: `host: wrong_seed_accepted …`, `host: output mismatch`, `host: bad input line`. Other lines are logged only.
- **Clock snapshots.** `clocks_before` and `clocks_after` are `{"exit": 0, "output": …}`; the output is an `nvidia-smi` CSV header and one value line (`timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,mig.mode.current`), all values non-empty and MIG exactly `Disabled`.
- **Hashes.** `provenance.json` `sha256` must hold 64-digit hex values and include at least `host`, `wide.ptx`, `run.py`, `host.cpp`, `graphics.cpp`, `ptx.cpp`, `common.hpp`, `oracle.hpp`, `build.sh`, `../queue/run.py`, `../queue/analyze.py`, `../domain/wide.cu`, `../domain/wide.frag.spv` and `../domain/base.vert.spv`. `lock.json` `sha256` equals it. The analysis checks presence and form; reconciling the values with the pre-submission manifest is the operator's step.
