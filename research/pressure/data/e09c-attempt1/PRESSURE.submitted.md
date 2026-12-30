# E09/E09b — balanced pressure, graphics completion path and shared-memory reservation

**Preregistration, written 2026-12-30T01:43Z, before any E09 or E09b collection. No outcomes yet.** Base revision `baebe87`; local changes: this record and `research/pressure/`. Follows [E08](DOMAIN.md#e08-criterion-not-met-in-all-four-conditions), whose records and frozen sources stay unchanged. After collection, decision rules do not change.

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
- **Reservation is not partitioning.** `sharedMemBytes` = 49152 reserves unused dynamic shared memory per block. It can only limit how many blocks an SM holds; the occupancy reached is not observed, and no occupancy level is claimed. The effect on graphics placement is unknown. 49152 is the largest request without a CUDA opt-in, which this extension path does not offer ([`ptx.cpp`](pressure/ptx.cpp)).
- **Clocks and DVFS.** Clocks are not locked. SM clock, power and temperature are recorded only before and after each process, not during trials. E08 endpoint SM clocks ranged from 915 to 1410 MHz. Conditioning, shuffling and per-restart ratios reduce but do not remove ramp and load-dependent frequency effects, including different clocks in solo and dual arms.
- **Scope and statistics.** One GPU and driver, one job per study, 4 restarts of 6 rows per cell. Thresholds are decision rules, not confidence bounds, and there is no multiple-comparison correction across cells or comparisons. The raster pass is not LIBERO, CUDA-runtime, PyTorch, OpenGL or RLinf.

## E09c preregistration

**Written 2026-12-30, before E09c collection.** E09c is a separate, fresh-pilot replication of E09b, using the existing E09b harness and unchanged decision rules. It does not modify, pool with, or reinterpret E09b. No E09c collection has occurred at preregistration.

- **Scope:** exactly one target width, 256, and its width-64 comparator; both use blocks 1024, path `deferred`, and shared-memory reservation 0 versus 49152. No other widths, block counts, paths, or reservation values.
- **Pilot and execution:** run a new E09c pilot, then the same E09b process/restart protocol and calibration, with four restarts, one attempt per process, and stop at the first failure. Do not reuse E09b pilot data or locks. The E09b harness remains unmodified.
- **Analysis:** apply E09b eligibility, global-validity, and decision criteria exactly as preregistered above, independently per width. Apply decisions only to ready-time ratios and eligibility under those existing rules. Do not pool E09b and E09c or pool restarts. No retry, replacement run, or further E09c run is allowed regardless of outcome.
- **Interpretation:** E09c's width-256 result is primary; width 64 is a reported comparator. The first apparent signal, the E09b width-256 ratio range 0.832–0.864, is exploratory and does not change criteria, qualify as a decision, or justify pooling.

Only the E09b decision rule applies: for each width, inconclusive unless the shared-0 cell is eligible in all four restarts and the 49152 cell passes the skew rule in all four; otherwise material benefit iff the slow-dual `ready_ns` ratio (49152 / 0) is ≤ 0.90 in all four restarts, else not material.

⸻

## Amendments

2026-12-30T01:43Z, before any collection; clarifications only, no design or threshold change:

- **Arithmetic.** A median of 6 is the mean of the two middle values, unrounded. Ratios are compared without rounding. The `C`, `Q`, path (≤ 0.90), E09b (≤ 0.90), balance (≤ 1.25) and [2400000, 3600000] ns limits are inclusive. Skew is strict: `10 × skew_ns <` the smaller of that restart and cell's `gfx` and `ptx` `elapsed_ns` medians.
- **stderr gates**, required in every process: `host: uuid_match=1`; `host: backend=embedded launch=VK_NV_cuda_kernel_launch module=wide.ptx function=chain output=host_coherent wait=fence`; `host: chosen gfx_family=A gfx_index=0 ptx_family=B ptx_index=0 priority=1.0` with `A ≠ B`; `host: wrong_seed_rejected side=gfx` and `side=ptx`. Forbidden: `host: wrong_seed_accepted …`, `host: output mismatch`, `host: bad input line`. Other lines are logged only.
- **Clock snapshots.** `clocks_before` and `clocks_after` are `{"exit": 0, "output": …}`; the output is an `nvidia-smi` CSV header and one value line (`timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,mig.mode.current`), all values non-empty and MIG exactly `Disabled`.
- **Hashes.** `provenance.json` `sha256` must hold 64-digit hex values and include at least `host`, `wide.ptx`, `run.py`, `host.cpp`, `graphics.cpp`, `ptx.cpp`, `common.hpp`, `oracle.hpp`, `build.sh`, `../queue/run.py`, `../queue/analyze.py`, `../domain/wide.cu`, `../domain/wide.frag.spv` and `../domain/base.vert.spv`. `lock.json` `sha256` equals it. The analysis checks presence and form; reconciling the values with the pre-submission manifest is the operator's step.
