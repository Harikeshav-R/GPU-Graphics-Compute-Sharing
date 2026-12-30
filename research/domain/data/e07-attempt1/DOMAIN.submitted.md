# E06–E08 — joint progress, queue routes and wider workloads

**Preregistered, not collected.** Written 2026-12-30T00:30Z, before any E06–E08 job. Base revision `b670f79`; local changes: this record and `research/domain/`. Follows [E04](LAUNCH.md) and [E05](BURSTS.md), whose records and frozen sources in `research/queue/` stay unchanged. Changes made before collection are listed under [amendments](#amendments); after collection, decision rules do not change.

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

Not run.
