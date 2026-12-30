# E06–E08 — joint progress, queue routes and wider workloads

**E06–E08: E06 Not established; E07 only the compute-only route compresses; E08 no condition compresses ([outcomes](#outcomes)). E06b: compute-only is a candidate for joint progress, conditional on a clock-rate bound; the serial controls did not work as designed ([E06b outcomes](#e06b-outcomes)).** E06–E08 preregistration written 2026-12-30T00:30Z, before any E06–E08 job. Base revision `b670f79`; local changes: this record and `research/domain/`. Follows [E04](LAUNCH.md) and [E05](BURSTS.md), whose records and frozen sources in `research/queue/` stay unchanged. Changes made before collection are listed under [amendments](#amendments); after collection, decision rules do not change.

## Questions and hypotheses

All three reuse E04's six arms. [Inference] The hypotheses are expectations, not established behaviour.

| Study | Question | Hypothesis | What would count against it |
| --- | --- | --- | --- |
| E06 | In dual arms, do both chains advance within the same 1 ms host windows? | With PTX on the compute-only queue (where E04 compressed), most full 1 ms windows of a dual trial hold progress of both sides; forced serial arms hold none. | Joint fraction below the bar, or a failed clock gate (no conclusion). Non-detection is not a negative. |
| E07 | Does compression depend on the queue or launch path that carries PTX? | The compute-only route compresses; CUDA-driver (native) launch does not. The graphics queue itself and a second graphics-family queue are open questions. | Compute-only fails the criterion, or native meets it. |
| E08 | Does compression persist with a 256×256 raster pass and many PTX blocks? | The compute-only route still compresses for both block counts. | Criterion not met or mixed. |

E08 is a representative pressure proxy, **not** LIBERO rendering or an RL workload.

## Design

### Binary and arguments

One binary, `./host MODE ROUTE`, one process per condition and restart. Every route creates the same Vulkan device: graphics family queues 0 and 1 and compute-only family queue 0, distinct families, equal priority 1.0, graphics family with compute capability and at least two queues.

| `ROUTE` | PTX side |
| --- | --- |
| `compute` | `VK_NV_cuda_kernel_launch` on the compute-only family, queue 0 (E04 embedded) |
| `same` | same extension on the graphics queue itself |
| `second` | same extension on graphics-family queue 1 |
| `native` | `cuLaunchKernel` on a nonblocking stream of the primary CUDA context, mapped pinned host output |

Graphics is always on graphics family queue 0. Embedded and native load the same PTX file.

| `MODE` | Graphics side | PTX side (grid × block threads) | Rounds | Verified words gfx / ptx | Emitted gfx / ptx |
| --- | --- | --- | --- | --- | --- |
| `base` | 1×1 fragment, storage buffer (E04 shader) | 1×32, `base.ptx` (frozen `queue/kernel.cu`) | 1048576 | 1 / 32 | 1 / 32 |
| `clock` | 1×1 fragment, timestamped | 1×32, `clock.ptx`, timestamped | 1048576 (fixed in code) | 772 / 803 | 772 / 803 |
| `wide` | 256×256 fragments to R32_UINT, copied to the buffer | 16×256, `wide.ptx` | 65536 | 65536 / 4096 | first 256 / first 256 |
| `heavy` | as `wide` | 256×256, `wide.ptx` | 65536 | 65536 / 65536 | first 256 / first 256 |

SPIR-V is built off-target with a pinned glslang (`domain/shaders.sha256`); PTX and host are built on the target (`domain/build.sh`).

### Arithmetic oracle

One step, in `uint32`: `x ^= x >> 16; x = x * 1664525 + 1013904223`. Graphics side seed is `seed ^ 0x80000000`; PTX side seed is `seed`. Call it `s`.

- `base`: lane `i` (graphics has lane 0 only) is `s + i` advanced `rounds` steps.
- `wide`, `heavy`: word `i` is `chain(s + (i & 255), rounds) ^ i`; `i` is `y*256+x` for graphics and `blockIdx.x*256 + threadIdx.x` for PTX.
- `clock`: lanes start at `s + lane` (1 graphics, 32 PTX). There are 257 checkpoints and 256 segments. At checkpoint `i`, lane 0 records `t_low, t_high` of the device clock and its `x` before mixing. For `i < 256`: `L_i = 2048 + ((x ^ t_low) & 4095)` if `i` is even, else `8192 − L_(i−1)`; every lane does `x ^= t_low` (lane 0's) and then `L_i` steps. Segments total 128 × 8192 = 1048576 steps. Words: graphics `[final x, 257 × (t_low, t_high, x)]`; PTX `[32 final lanes, 257 × (t_low, t_high, x)]`. Timestamps are device inputs replayed by the oracle; they must strictly increase.

The host poisons outputs with `0xA5A5A5A5` before timing (raster attachments are cleared to `~s`) and checks **every** verified word after it; an expected value equal to the poison (or the clear value) fails. The first check of each side in each process must also reject the seed `s ^ 0x40000000`. The analyzer replays only the emitted words, so the full wide/heavy check rests on the host's `*_checked` counts.

### Schedule

`out(s)` is the first SplitMix64 output from state `s` (state += `0x9e3779b97f4a7c15`, then the standard two-multiply finaliser). For restart `r` and block `b`: `key = out(out(42 + r) + b)`. Block order is a Fisher–Yates shuffle of `[gfx, ptx, gp, pg, dual_gp, dual_pg]` (`i` from 5 down to 1, swap with `j = next() mod (i+1)`) using the stream seeded with `key`. The arm's `seed` is the low 32 bits of `out(key + 1 + a)`, `a` its index in the unshuffled list.

| Arm | Submission |
| --- | --- |
| `gfx`, `ptx` | one side |
| `gp`, `pg` | first side, wait for completion, then second |
| `dual_gp`, `dual_pg` | both in that order, then wait for both |

A measured process runs blocks 0–7 of restart `r`'s schedule: 0–1 warm-up, 2–7 measured. All conditions of a restart see the same seeds.

### Process order

One job per study, one attempt. First a conditioning process (`base compute`, blocks 0–1 of restart 0), timing excluded but outputs and gates checked. Then restarts `r` = 0–3; in each, the condition list below rotated left by `r`.

| Study | Conditions (`MODE ROUTE`) | Processes |
| --- | --- | --- |
| `e06` | clock compute, clock native, base compute, base native | 1 + 16 |
| `e07` | base compute, base same, base second, base native | 1 + 16 |
| `e08` | wide compute, wide native, heavy compute, heavy native | 1 + 16 |

The driver requires `CUDA_VISIBLE_DEVICES` to be the assigned GPU's full UUID, removes `CUDA_LAUNCH_BLOCKING`, checks that binaries and sources are unchanged between processes, and stops at the first failure with no retry, replacement or exclusion.

## Interface and provenance

From the built directory: `python3 run.py OUTDIR e06|e07|e08`, then `python3 analyze.py OUTDIR` (prints and writes `OUTDIR/summary.json`). `job.sh` wraps build, submission (240 s limit on the run) and sanitization.

```
OUTDIR/provenance.json
OUTDIR/status.json
OUTDIR/conditioning/base-compute.{csv,stderr}
OUTDIR/restart<r>/<mode>-<route>.{csv,stderr}
```

- **`provenance.json`:** `study`; `sha256` of the built directory and of the `../queue/` files used; `platform`, `python`, `revision`, `local_changes`, `gxx`; `protocol` = `master_seed` 42, `restarts` 4, `blocks` 8, `warmup_blocks` 2, `rounds` per mode, `conditions`, `order` (process names).
- **`status.json`:** `study`, `complete`, `error`, `processes[]` = `name, mode, route, restart` (null for conditioning)`, argv` (`["./host", mode, route]`)`, launched_utc, ready_s, ended_utc, clocks_before, clocks_after, exit, rows, csv_sha256, stderr_sha256`.
- **Shapes:** `sha256` maps a path relative to the built directory (or `../queue/<name>`) to hex. `protocol.rounds` maps mode to integer; `conditions` is a list of `[mode, route]`; `order` and process names are strings such as `conditioning/base-compute` and `restart0/clock-compute`. `revision`, `local_changes`, `gxx` and clock snapshots are command records `{exit, output}`. A clock `output` is an `nvidia-smi` CSV header line and one value line (`timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,mig.mode.current`), taken before and after each process; all values non-empty and the MIG value exactly `Disabled`.
- **Host stdin:** `block arm seed` per line.
- **CSV header:** `block,arm,seed,gfx_rounds,ptx_rounds,elapsed_ns,skew_ns,gfx_checked,ptx_checked,words`. `seed` is before the graphics XOR; both round columns hold the mode's rounds, also for an inactive side; checked counts are correct words (0 for an inactive side); `words` is colon-separated decimal within `uint32`, graphics then PTX, active sides only.
- **Timing:** host steady clock in ns. `elapsed_ns` runs from before the first submission to completion of all the arm's work; recording, poisoning and checking are outside it. `skew_ns` (dual arms only, else 0) runs from that same start to return of the second submission call. Exit codes: 0 end of input, 2 setup/API/timeout (2 s), 3 output mismatch, 64 usage.
- **Backend lines:** `host: backend=native context=primary stream_flags=0x1 cuda_driver=<n> module=<base|clock|wide>.ptx function=chain output=mapped_pinned_host wait=poll`, or `host: backend=embedded launch=VK_NV_cuda_kernel_launch module=<…>.ptx function=chain output=host_coherent wait=fence` (`heavy` uses `wide.ptx`). The native route's `chosen` line carries the compute-only family as `ptx_family` and `ptx_index=native`.
- **stderr gate lines** (all start `host: `): `mode=<m> route=<r>`, `uuid_match=1`, one `backend=native …` or `backend=embedded …` line naming the PTX module, one `chosen gfx_family=A gfx_index=0 ptx_family=B ptx_index=0|1|native priority=1.0` line consistent with the route, and `wrong_seed_rejected side=gfx` / `side=ptx`. Device, driver, feature (including `shaderDeviceClock` in clock mode) and queue-family lines are logged for the record.

At execution also keep the source snapshot, this record as submitted, checksums, `env.txt`, `build.sha256`, offline SASS, job log and launch-relevant environment variables.

## Gates and analysis

### Global validity

Any failure makes the whole study **Inconclusive** and no metrics are reported: complete process set in order; exit 0; argv; CSV/stderr hashes; complete clock snapshots with MIG exactly `Disabled`; recorded protocol and well-formed hashes; stderr gates and queue choice; exact row schedule, shape and full checked counts; words within `uint32`; `skew_ns ≤ elapsed_ns`; exact replay of every emitted word.

The analyzer requires hashes for the built files (binary, SPIR-V, PTX), the `domain/` host, kernel, shader, driver, analyzer and build sources, and the reused `queue/` files (`run.py`, `analyze.py`, `kernel.cu`, `chain.frag`, `quad.vert`). It checks only that they are present and well formed. The operator reconciles `provenance.json` hashes with the pre-submission records (`build.sha256`, manifest) before reporting a result.

### Timing, all studies

Per condition and restart, over measured blocks 2–7, take each arm's median. Never pool restarts for this.

- `C = max(dual_gp, dual_pg) / min(gp, pg)`; `Q = max(dual_gp, dual_pg) / (gfx + ptx)`.
- A restart **compresses** if `C ≤ 0.80` and `Q ≤ 0.80`.
- **Skew requirement:** in each restart and each dual order, at least 5 of 6 measured rows have `skew_ns < 0.10 × min(gfx, ptx)` medians. Otherwise the condition's timing is **Inconclusive**.
- Condition label: **Candidate compression** (4/4 restarts compress), **Criterion not met** (0/4), **Mixed** (otherwise).

There are no other balance gates: unlike E03/E04, no solo-duration ratio or serial-over-sum window is required. Report all medians, ratios and skews.

### E06: clock bins

Each side uses only its own device clock; the two clocks are never compared.

- **Clock gates, per clock condition:** strictly increasing ticks in every row, warm-ups included (the host oracle also rejects such a row, which then is a global failure); in each restart and side, over the six measured solo rows, median Pearson `r(t_(i+1) − t_i, L_i) ≥ 0.95` and median `|r(t_(i+1) − t_i, L_(i−1))| < 0.8` for `i ≥ 1` (paired lengths are anticorrelated by construction); no impossible bounds in any measured row; zero joint bins in every `gp` and `pg`. A failure invalidates that route's clock result.
- **Rate:** per restart and side, `R = 1.05 × max` over measured solo rows of `(t_256 − t_0) / elapsed_ns`. [Inference] This is **assumed**, not proven, to be at least the clock's maximum ticks per host ns in that restart.
- **Bounds:** for a row of elapsed `T`, checkpoint `i` lies, in ns from submission start, in `[(t_i − t_0)/R − 2000, T − (t_256 − t_i)/R + 2000]`, clipped to `[0, T]`. `lo > hi` is impossible. The argument: no time passes faster than `R` allows between the first sample and `i`, or between `i` and the last, and both ends lie inside the timed interval.
- **Bins:** `floor(T / 1 ms)` full bins anchored at submission start. A side progresses in a bin if two consecutive checkpoints have their entire bounds inside it. A bin is joint if both sides do. All full bins are the denominator.
- **Primary criterion (`clock compute` only):** in every restart and each dual order, pooling its measured rows, at least 30 full bins and joint/full ≥ 0.80.
- **Instrumentation:** `clock compute` and `base compute` must both compress in every restart, and each side's solo median in the clock run must be within a factor 1.25 of the base run in the same restart.

| E06 verdict | Condition |
| --- | --- |
| **Inconclusive** | global failure, `clock compute` fails its clock gates, or `clock compute`/`base compute` fails the skew requirement |
| **Candidate joint progress** | primary criterion, both compression requirements and instrumentation all hold |
| **Not established** | otherwise |

`clock native` and its comparison with `base native` are reported descriptively, including bound widths where uncertainty is wide; no negative claim follows from non-detection. Bins recomputed with `R` factor 1.10 are a sensitivity report, never a verdict.

### E07: routes

Report each route's label, `C` and `Q` per restart. A route is eligible for comparison with `base compute` (`comparison_eligible`) only if, in every restart, both solo medians are within a factor 1.10 of `base compute` and neither condition's timing is Inconclusive; otherwise the difference is not attributed to the route and this is logged. Eligibility alone does not establish a cause.

### E08: workloads

Report each of the four conditions' label, absolute medians, `C` and `Q`; queue benefit is claimed only where compression holds. `C_heavy / C_wide` per route and restart is descriptive only. Throughput, or its absence, is not a concurrency claim.

## Decisions

- **Device clocks plus host bounds for E06.** Totals (E03–E05) cannot say when each chain advanced. Cross-API flag spinning was rejected earlier for hang risk and unspecified visibility ([E03](QUEUE.md#alternatives-considered), [detector review](DISCRIMINATOR.md)); tracing was not adopted because it perturbs or does not cover both APIs ([profiling](PROFILING.md)). Clock values feed state and segment length so the reads cannot be folded away.
- **Own-clock bounds, not cross-clock alignment.** `clockRealtime2x32EXT` and `%globaltimer` are not assumed to share an epoch, unit or rate.
- **Four restarts, six measured blocks, rotated condition order.** Keeps each study in one bounded job; rotation spreads order and ramp effects. This is a smaller sample per condition than E04.
- **`compute` as the reference route**, because it is the only arrangement with observed compression.

## Limitations

- **Joint bins are not simultaneity.** Alternation finer than 1 ms (time slicing, context or channel switching at tens of µs) would also fill both sides' bins. It does not show simultaneous instruction issue, SM co-residency or spatial partitioning.
- **Rate and clock motion.** If a clock runs faster in some dual row than `R`, bounds can be wrong and not merely wide; the impossible-bounds check catches only some cases. If it runs slower, bounds widen (about the unexplained time `T − span/R`) and joint bins are under-counted. Endpoint clock snapshots do not show clocks during a trial.
- **Compiler and driver dependence.** Clock-read placement relative to the loop is checked in SPIR-V and requested in PTX (`asm volatile` with a memory clobber); neither fixes the machine code. Instrumented shaders may schedule differently from `base`; the 1.25 and compression gates bound, but do not exclude, that. Segments use data-dependent lengths, so clock and base runs are not identical work.
- **Barriers differ by route and mode.** Each command buffer ends with an all-commands-to-host barrier; raster modes add attachment and copy dependencies. On a shared queue (`same`) submission order and barriers may serialize work for reasons unrelated to hardware sharing. Route results describe arrangements, not causes.
- **Native comparison confounds** context, channel group, launch path, output allocation and wait method ([E04](LAUNCH.md#tradeoffs-and-limits)).
- **Workload scope.** Base and clock use one fragment (helper invocations possible). Wide/heavy use a full-screen pass with uniform per-fragment loops: no geometry load, textures, blending, depth or LIBERO assets. One A100, one driver, one process. Not CUDA-runtime, PyTorch, OpenGL or RLinf.
- **Throughput.** `C` and `Q` are decision thresholds, not confidence bounds; changed clocks under combined load can produce or hide compression.

All studies log anomalies (warm-up outliers, clock steps, non-host stderr lines, gate failures) without excluding rows.

## Amendments

2026-12-30T00:31Z, before any collection; no decision threshold or design change:

- E07 output `attributable_to_route` renamed `comparison_eligible`; same condition.
- MIG must read exactly `Disabled` (`[N/A]` no longer accepted by the analysis).
- Stated the existing host command `./host`, the `uint32` range of emitted words, and that hash reconciliation is the operator's step.

## Outcomes

Recorded 2026-12-30T00:38Z. Each study ran once, one job, no retry, on OSC Ascend `debug-nextgen`, one A100-PCIE-40GB (non-MIG), driver 580.95.05, CUDA 12.6; all exit 0 with complete process sets. One shared build of revision `b670f79` plus the uncommitted staged files (`source.tar.gz`, `manifest.sha256`, `presubmit.txt` in each directory).

| Study | Submitted (UTC) | Job time | Evidence | `summary.json` digest | Independent check |
| --- | --- | --- | --- | --- | --- |
| E06 | 2026-12-30T00:32:48Z | 34 s | [`e06-attempt1`](domain/data/e06-attempt1/SHA256SUMS) | `5be183c4…` | [result](domain/independent/e06-attempt1.json) |
| E07 | 2026-12-30T00:34:14Z | 35 s | [`e07-attempt1`](domain/data/e07-attempt1/SHA256SUMS) | `574c079f…` | [result](domain/independent/e07-attempt1.json) |
| E08 | 2026-12-30T00:35:42Z | 29 s | [`e08-attempt1`](domain/data/e08-attempt1/SHA256SUMS) | `6882afcb…` | [result](domain/independent/e08-attempt1.json) |

[Observation] No global validity failure, and every condition met the skew requirement (6/6 rows, both orders, all restarts). Controls in all three: forced-serial arms in every condition, wrong-seed rejection per side and process, full host output checks and replay of emitted words. The compression threshold is `C` and `Q` at most 0.80 in all four restarts. The separate checker ([`reduce.py`](domain/independent/reduce.py), [`oracle.c`](domain/independent/oracle.c)) replayed 780 rows per study, found no problems and reached the same verdicts. Commands: [E06](domain/data/e06-attempt1/commands.txt), [E07](domain/data/e07-attempt1/commands.txt), [E08](domain/data/e08-attempt1/commands.txt).

### E06: Not established

| Condition | `C` (r0–r3 range) | `Q` | Restarts compressed |
| --- | --- | --- | --- |
| clock compute | 0.519 | 0.519 | 4/4 |
| base compute | 0.519 | 0.519 | 4/4 |
| clock native | 1.021–1.029 | 1.016–1.029 | 0/4 |
| base native | 1.021–1.028 | 1.016–1.029 | 0/4 |

- [Observation] Clock gates pass on both routes (median `r` 1.0, median |lag-1| 0.48–0.55, no impossible bounds, zero forced-serial joint bins). Clock-over-base solo medians are 1.003–1.005.
- [Observation] `clock compute` certifies **0 of 66** joint bins in every restart and dual order (serial 0 of 132). All eight restart-order checks miss 80%; this is the only unmet condition. `clock native` also has 0 joint bins. `R` factor 1.10 changes nothing.
- **The detector was blind, so this is not evidence against joint progress.** The raw bound width is `H = T − (t_256 − t_0)/R + 4 µs`. PTX in the embedded dual rows has `H ≈ 1.36 ms`, wider than a 1 ms bin: PTX qualified in 0 of 528 bins while graphics qualified in all 528.
- **The forced-serial control had no power.** [Inference] `H` uses the whole arm's `T`; in serial rows `T ≈ 22.4 ms` against a side span of about 11–12 ms, so `H` exceeds 11 ms and no serial bin could qualify for either side. Zero serial joint bins follows from the bounds and does not test the detector.
- [Observation, exploratory, post hoc] Embedded dual clock spans and largest sample gaps match solo. [Inference] If `R` holds and the clocks keep counting while switched out, the two chains' lifetimes overlapped by at least 9.6 ms without long slicing. Native `dual_pg` PTX shows a mid-chain gap of about 11.9 ms. The fragment clock's behaviour across a switch is unverified. None of this changes the verdict.

### E07: only the compute-only route compresses

| Route | `C` | `Q` | Restarts compressed | Solo over `compute`, gfx / ptx | `comparison_eligible` |
| --- | --- | --- | --- | --- | --- |
| `compute` | 0.519 | 0.519 | 4/4 | reference | — |
| `same` | 0.999–1.000 | 0.999 | 0/4 | 1.000 / 1.000 | yes |
| `second` | 1.012–1.019 | 1.009–1.015 | 0/4 | 1.001–1.013 / 1.014 | yes |
| `native` | 1.022–1.029 | 1.016–1.029 | 0/4 | 1.011 / 0.997–1.012 | yes |

`compute` is **Candidate compression**; the other three are **Criterion not met**. [Inference] On `same`, submission order or barriers alone could serialize the work. The result does not separate queue family from engine, channel or runlist, and `native` adds context and API differences. It is an elapsed-time result, not proof of concurrency. The `second`-queue hypothesis was open; it did not compress.

### E08: criterion not met in all four conditions

Ranges of restart medians over r0–r3; times in ms.

| Condition | gfx | ptx | serial | dual | `C` | `Q` |
| --- | --- | --- | --- | --- | --- | --- |
| wide compute | 2.82–3.11 | 0.73–0.80 | 3.55–3.91 | 3.93–4.83 | 1.23–1.26 | 1.23–1.26 |
| wide native | 2.81–3.55 | 0.85–1.05 | 3.66–4.70 | 3.79–4.93 | 1.04–1.06 | 1.00–1.10 |
| heavy compute | 2.83–3.74 | 1.48–1.97 | 4.30–5.84 | 4.47–5.88 | 1.01–1.28 | 1.01–1.28 |
| heavy native | 2.80–3.25 | 1.60–1.86 | 4.45–5.22 | 4.40–5.46 | 1.02–1.05 | 1.00–1.07 |

`C_heavy / C_wide` is 0.81–1.04 (`compute`) and 0.96–1.01 (`native`), descriptive only. The E08 hypothesis is not supported: **E04's compression did not extend to these workloads.** This is weak negative evidence:

- In `wide compute`, graphics alone is about 0.80 of `gfx + ptx`, so `Q ≤ 0.80` would have needed almost complete overlap.
- Solo medians shift between restarts, and endpoint SM clocks range from 915 to 1410 MHz (210 MHz before conditioning).
- The timed graphics arm in `wide` and `heavy` includes the attachment clear, render pass and image-to-buffer copy, not only shading. `C` and `Q` cannot separate these from the fragment work.
- Contention, clock scaling, raster and copy barriers and switching cannot be separated. No queue benefit is claimed, and nothing here shows time slicing.

### Anomalies

[Observation] Warm-up block 0 `dual_pg` took about 22.3–22.4 ms against a median near 11.6 ms in restarts 0 and 2: both compute conditions in E06 and `base compute` in E07. Warm-ups are excluded; no rows were removed otherwise. E08 logged none, despite the variation above.

## E06b — preregistration

Preregistration as written before collection; [outcomes](#e06b-outcomes) follow. Written 2026-12-30T00:38Z, after E06–E08 outcomes and before any E06b job. A fresh job with new data, not a re-analysis: **E06 stays Not established and no earlier verdict changes.** The 2 ms bin is chosen post hoc from E06's measured uncertainty (about 1.36 ms).

**Question.** With bins wider than that uncertainty, do the graphics and PTX chains progress in the same bins, on each queue route?

**Design.** Study `e06b`: E06's clock shader, PTX, binary interface, schedule, gates and replay. Conditions `clock compute`, `clock same`, `clock second`, `clock native`, rotated left by restart over four restarts, after one excluded `base compute` conditioning process (1 + 16 processes).

**Rules, per route.** Global validity, the E06 clock gates, compression (`C` and `Q` at most 0.80 in all four restarts) and the skew requirement are as above, with these differences:

- Bins are **2 ms**. Every restart and dual order needs at least 30 full bins and joint/full ≥ 0.80; forced serial arms must have zero joint bins.
- `R` factor 1.05 is primary; 1.10 is diagnostic only.
- There is no concurrent `base` run and no 1.25 perturbation gate. E06 is the only prior for the instrumentation's effect.

| Route label | Condition |
| --- | --- |
| **Inconclusive** | a global failure, or that route fails a clock gate or the skew requirement |
| **Candidate joint progress** | compresses 4/4 and passes the bin criterion in every restart and dual order |
| **Not established** | otherwise |

The study is reported per route. Also report, per route, order and side: the range of `H = T − (t_256 − t_0)/R + 4 µs` (before clipping), the count of dual rows with `H ≥ 2 ms` (blind), and the largest sample gap `max (t_(i+1) − t_i)/R`.

**Limits.**

- A candidate does **not** show simultaneous instruction issue or SM co-residency; alternation finer than 2 ms passes.
- Bounds are conditional on `R` being a true upper rate, which is assumed.
- A blind row or route gives no negative result. A route that does not compress has a long `T`, so its bounds are wide and it cannot be a candidate.
- The serial zero-bin gate is expected to pass trivially, as in E06 (`H` over 11 ms in serial rows), so it is a consistency check and not a negative control.
- A compressed dual row of about 11.6 ms has five full bins, so six rows give exactly the 30-bin minimum; shorter rows would fail it.

### E06b amendment: secondary affine host-clock diagnostic

Added 2026-12-30T00:40Z, before any E06b collection, to address the blind forced-serial control. It is secondary: **primary bounds, gates and route labels are unchanged.**

**Brackets.** With `DOMAIN_BRACKETS=1` (set by `job.sh` for `e06b`), each clock-mode process writes one stderr line per CSV row, in row order: `bracket START_NS END_NS`, the `elapsed_ns` endpoints on the host steady clock, relative to the first row's start. This is a global gate: exactly one line per row, first start 0, `END − START = elapsed_ns` exactly, and each start not before the previous end; otherwise the study is Inconclusive. The `base compute` conditioning process has none.

**Model.** Per process and side, `host_ns = a × tick + b`, `a > 0`, to within 2000 ns, fitted to **all** rows with that side active, warm-ups included: each row's mapped first tick is at least `START − 2000` and its mapped last tick at most `END + 2000`. The feasible `(a, b)` form a polygon. If it is empty or unbounded, or ticks are not monotonic across rows, the diagnostic is unavailable for that process and side.

**Bounds and bins.** Each sample lies between the minimum of `a × tick + b` over the polygon minus 2000 ns and the maximum plus 2000 ns, intersected with its row's bracket. Bins are 2 ms from the row's start, with the same side-progress and joint rules as the primary. Coverage is a side's progressing bins over all full bins.

**Serial negative control.** Per route, restart and serial order (`gp`, `pg`), pooling measured rows: it qualifies only if **each** side alone covers at least 30% of full bins **and** there are zero joint bins. A side below 30% leaves the control uninformative. Joint fractions of the dual orders are reported for every route and restart.

**Implementation.** [`affine.py`](domain/affine.py) (tests: `test_affine.py`), written before collection: `python3 -B affine.py OUTDIR` writes `OUTDIR/affine.json`, diagnostic only. It clips the polygon in exact rationals, relaxes limits and sample bounds by a further 1 ns for timer truncation, requires ticks strictly increasing within and across rows, reports arm coverage over measured rows, and marks a route's control qualified only if all four restarts qualify. `analyze.py` and `job.sh` do not require or run it; the operator stages it with the sources.

**Limits.** The result is conditional on an empirical model: a fixed linear relation between one device clock and the host clock for a whole process. Clock-rate changes or stops would break it; an empty polygon catches some violations, not all. Each side is fitted separately, and no shared clock between graphics and PTX is assumed. A qualifying serial control does not establish simultaneous execution in dual rows.

## E06b outcomes

Recorded 2026-12-30T00:47Z. One job, no retry, submitted 2026-12-30T00:42:30Z, 34 s, exit 0, same cluster, GPU model, driver and CUDA version as E06–E08. No global validity failure; skew 6/6 rows in both orders, every condition and restart.

### Primary (preregistered)

| Route | `C` | `Q` | Joint / full 2 ms bins, each dual order, each restart | Forced serial | Label |
| --- | --- | --- | --- | --- | --- |
| `compute` | 0.519 | 0.518–0.519 | 30/30 | 0/66 | **Candidate joint progress** |
| `same` | 0.999–1.000 | 0.999–1.000 | 0/66 | 0/66 | Not established |
| `second` | 1.013–1.019 | 1.010–1.016 | 0/66 | 0/66 | Not established |
| `native` | 1.022–1.029 | 1.016–1.029 | 0/66 | 0/66 | Not established |

Clock gates pass on all routes. `R` factor 1.10 gives the same counts. **E06 stays Not established**, and E07 and E08 are unchanged.

| Dual rows, `H` in ms (blind if at least 2) | gfx | PTX |
| --- | --- | --- |
| `compute` | 0.55–0.57 | 1.33–1.36 |
| `same`, `second` | 11.3–12.0, all blind | 12.1–12.7, all blind |
| `native` `dual_gp` | 11.8–12.0, all blind | 12.3–12.4, all blind |
| `native` `dual_pg` | 11.9–12.1, all blind | 1.09–1.24 |

- **Primary serial control: structurally blind.** `H` includes the whole arm's elapsed time, so serial rows cannot qualify either side for any bin. The 0/66 results do not show that the detector rejects serial execution.
- **Non-compute routes are blind too** wherever both sides are needed: their 0/66 dual counts are not evidence against joint progress.

### Affine diagnostic: serial control failed

[Observation] All fits succeeded (0.99996–1.00005 ns per tick; widest bounds 20–56 µs), and every side covers at least 34/66 serial bins, above the 30% bar. The zero-joint requirement fails: serial orders have joint bins, generally 6/66 (one per row; `second` `gp` 4–6). **`control_qualified` is false for every route and restart.** Dual joint counts per order are 30/30 for `compute` and 6/66 for the others.

[Inference, post hoc] Each serial joint bin is the one containing the handoff from the first side to the second (gaps of 32–553 µs), so a 2 ms bin can hold progress of both sides without overlap. The preregistered rule was misdesigned for bounds this tight. It is not changed or rescued, and no dual result is read as a negative. A single joint bin is not evidence of overlap.

### Reading the compute result

- [Inference] In all 48 measured `compute` dual rows, all five full bins are joint (240/240). One uninterrupted run-to-completion handoff can make at most one bin joint, so this is **conditional evidence against running one chain to completion and then the other**. It depends on `R` being a true upper rate and on the clock reads reflecting when work ran.
- It is **not** proof of simultaneous instruction issue or SM co-residency. Alternation finer than 2 ms passes, and the bins cover only the first 10 ms of rows lasting about 11.6 ms.
- It does not identify why this route differs (queue family, engine, channel, runlist or barriers), and says nothing about native CUDA with OpenGL, or about E08's wider workloads.
- E06b has no uninstrumented comparator; the instrumentation's effect rests on E06's `base` runs.

### Post hoc: raw clock gaps

[Observation, exploratory] In raw device ticks, with no clock-accuracy assumption, all 24 measured `native` `dual_pg` rows have exactly one PTX gap over a million ticks, of 11.92–11.95 million, at checkpoint 49–50. `dual_gp` has none (largest 0.36–0.40 million), and `compute` has none on either side (largest under 68,000). The primary summary's maximum sample gap of about 11.4 ms for the same rows is a different quantity: ticks divided by the assumed upper rate `R`, a lower bound on time. No cause is identified. The fragment clock's behaviour across a switch is unverified.

[Observation] Warm-up `dual_pg` on `compute` took about 22.4 ms against a median near 11.6 ms in restarts 0 and 2. Warm-ups are excluded from the primary; the affine fit uses them.

### Evidence and verification

- Data: [checksums](domain/data/e06b-attempt1/SHA256SUMS), [commands](domain/data/e06b-attempt1/commands.txt), [environment](domain/data/e06b-attempt1/env.txt), [job log](domain/data/e06b-attempt1/job.log), [submitted record](domain/data/e06b-attempt1/DOMAIN.submitted.md), [`summary.json`](domain/data/e06b-attempt1/out/summary.json) (`f7d0decc…`, [digest](domain/data/e06b-attempt1/analysis.sha256)), [`affine.json`](domain/data/e06b-attempt1/out/affine.json) (`bde8c468…`, [digest](domain/data/e06b-attempt1/affine.sha256)).
- Independent reduction: [result](domain/independent/e06b-attempt1.json) and [comparison](domain/independent/e06b-comparison.json), 1,068 values with no mismatch, 780 rows replayed. Affine bound widths were not compared exactly (the two report different statistics, within about 0.5 µs). [Script and result digests](domain/independent/SHA256SUMS). From `research/domain/independent/`: `python3 reduce.py ../data/e06b-attempt1/out --evidence ../data/e06b-attempt1`.
- Hash check: every entry in the four attempts' `SHA256SUMS`, `analysis.sha256`, `affine.sha256` and `independent/SHA256SUMS` matches the files.
- Reproduction: re-running the archived `analyze.py` (and `affine.py` for E06b) from each `source.tar.gz` on a copy of `out/` gives the recorded digests for E06, E06b, E07 and E08. Needs Python 3 and a C++17 compiler, no GPU:

```sh
# from research/domain/
tmp=$(mktemp -d)
tar xzf data/e06b-attempt1/source.tar.gz -C "$tmp"
cp -R data/e06b-attempt1/out "$tmp/out"
(cd "$tmp/domain" && python3 -B analyze.py ../out && python3 -B affine.py ../out)
shasum -a 256 "$tmp"/out/summary.json "$tmp"/out/affine.json
```
