# E05 — how fine can graphics and compute alternate?

**2026-12-29 · Preregistered, not collected.** Written before any E05 data. Follows [E04](LAUNCH.md). Runner: [`queue/bursts.py`](queue/bursts.py). One job, five process pairs, within existing authorization and [OSC policy](OSC.md).

## Question

E04 ran one roughly 11 ms graphics chain and one PTX chain per trial. Its totals could not say how finely the GPU can move between the two: a chain that long spans many possible slices or one.

E05 asks a narrower question with host clocks only: **does this stack hold the GPU for one side for a fixed 2 ms or more while that side is idle?** That is a non-work-conserving minimum dwell, not a scheduling quantum, which an idle owner may give up early. E05 does not ask whether the two sides run simultaneously.

## Method

- **Unchanged from E04:** `host`, `kernel.ptx`, shaders, both backends (embedded `vkCmdCudaLaunchKernelNV`, native `cuLaunchKernel`; see [arms](LAUNCH.md#arms)), the six arms, the block schedule and per-restart order.
- **Segments:** 32768 rounds on both sides, about 0.35 ms solo (expected, not gated). No calibration.
- **Burst:** K = 12 successive rows of one arm, same `block` field. The first seed is the E04 schedule seed for that restart, block and arm. Each later seed is

  `next = rotl32(seed, 7) ^ gfx_word ^ ptx_word0 ^ 0x9e3779b9`

  where a side the arm does not run contributes nothing.
- **Online:** the runner writes one request line, waits for that row, and only then computes and writes the next. No later work is queued.
- **Process:** 8 blocks of six bursts, in E04's shuffled arm order per block. Blocks 0–1 are warm-up, 2–7 measured: 576 rows, 72 measured rows per arm. No other conditioning.
- **Tiny trailer:** after the bursts, six alternating `gfx`, `ptx` solo pairs (12 rows) with both round fields 16, `block` 8 and seeds 1–12 in order. They are verified like every row and excluded from all verdicts; they serve only the [overhead sensitivity](#overhead-sensitivity).
- **Pairs:** five restarts, each a fresh embedded and a fresh native process, embedded first for even restarts, all in one job.
- **Timing:** for every row the runner takes host monotonic nanoseconds just before writing the request and just after reading the answer. A burst's duration `T` runs from the first before-write to the last after-read. `host`'s own `elapsed_ns` per row is used for compression.
- **Oracle:** every row, warm-ups included, is checked by the host and recomputed offline, including the seed recurrence.

Two alternatives were rejected. Reading one API's output live from the other to watch progress needs visibility that the two APIs do not promise. Correlating GPU timestamps across them adds clock motion uncertainty. The causal bound below needs neither.

## Causal bound

Take a burst of a two-sided arm and suppose:

1. graphics and PTX are two separate exclusive ownership domains, and a segment executes only while its domain owns the GPU;
2. once a domain takes ownership it keeps it for at least `d`, **even when it is idle** (non-work-conserving).

Row `k+1` depends on both outputs of row `k`, so it is submitted only after both segments of row `k` have finished. The rows therefore occupy disjoint, ordered windows. Each window holds execution by both domains, so it holds at least one ownership transition. Picking one per window gives K transitions and at least K−1 full tenures between the first and the last, all inside `T`:

$$(K-1)\,d \le T \quad\Rightarrow\quad d \le T/(K-1)$$

No GPU clock or execution rate is assumed. Host overhead (CPU oracle, command recording, pipes, verification) only lengthens `T`, so the bound stays valid and becomes looser.

The primary statistic, per process and per dual order (`dual_gp`, `dual_pg`), is the median over the six measured bursts of `T/(K−1)`. A median below 2 ms is inconsistent with `d ≥ 2 ms`. The threshold leaves room for the host's CPU cost inside `T`. A median of 2 ms or more means only that the bound was not tight enough: it does not show that a long dwell exists.

This excludes an idle hold only. A work-conserving scheduler that gives each side a slice of 2 ms or more, but moves on as soon as the owner runs out of work, turns over just as fast.

## Controls

All deterministic, same segments, seeds recurrence and process.

| Arm | Role |
| --- | --- |
| `gfx`, `ptx` | Solo cost of a row, host overhead included. No two-domain transition is required, so their `T/(K−1)` is not a turnover measure. |
| `gp`, `pg` | Both sides run, strictly one after the other. The bound applies to them too and `T/(K−1)` is reported. A passing forced serial arm is an **explicit counterexample to reading turnover as concurrency**: it passes with no overlap at all. |
| `dual_gp`, `dual_pg` | Primary for turnover; compared with serial and solo for compression. |
| Both backends | Same thresholds, judged separately. Native is **not** required to be negative. |

## Validity

The run-complete gate is shared: a job that did not finish every process without error, in the preregistered order, makes **both** backends **Inconclusive**. So does a missing or malformed binary/source hash record. Otherwise validity is judged per backend: a failure of any of the first three gates below in any of its five processes, or missing data, makes that backend **Inconclusive**. The skew gate affects compression only. Everything is retained: no retry, replacement or outlier removal.

- E04's device, feature, queue, identity (UUID match, backend log line), binary and source hash, clock-record and completeness gates; clock records before and after each process; all logs kept.
- Every output exact, every seed matching the recurrence, each side rejecting the wrong seed.
- **Timing consistency:** one monotonic bracket per row, in order, with `after − before ≥ elapsed_ns ≥ skew_ns` on every row.
- **Skew (compression only):** a measured dual row meets it if its submission skew is below 10% of the shorter solo median (`gfx`, `ptx`; that process, measured rows). At least 95% of measured rows (69 of 72) for each dual order in each process must meet it, or that backend's compression is **Inconclusive**. Its turnover result stands: the bound holds however late the second submission was. At this scale single launches jitter, so a row failing E04's limit is not itself invalid; failing rows are counted and kept.

E04's 5–25 ms solo window, serial-equals-solo-sum gate and cross-backend solo gate are not applied: E05 does not assume solo and serial costs add at this scale. Those ratios are reported; the cross-backend solo ratios (larger over smaller `gfx` and `ptx` medians of each pair) are computed and reported by hand, as `summary.json` does not contain them.

## Outcome rules

Each valid backend gets a count of restarts, out of five, meeting each criterion. The two counts are reported separately.

| Criterion | A restart meets it when |
| --- | --- |
| **Fast turnover** (primary) | median `T/(K−1)` < 2 ms in **both** dual orders |
| **Compression** | with per-arm medians of host `elapsed_ns` over 72 measured rows, the slower dual is ≤ 0.8 × the faster serial **and** ≤ 0.8 × (`gfx` + `ptx`) |

| Result | Condition | Permitted statement |
| --- | --- | --- |
| **Primary positive** | embedded valid, fast turnover 5/5 | On this stack, under an exclusive two-domain hypothesis, the median of burst upper bounds `T/(K−1)` was below 2 ms in each dual order and restart: no fixed idle-holding dwell of 2 ms or more. |
| **Combined** | embedded valid, both criteria 5/5 and skew gate met | The above, and separately the same job's dual rows finished materially sooner than its serial rows and solo sum. |
| Otherwise | fewer than 5 | Report the counts and values; no claim from them. |
| **Inconclusive** | a validity failure; for compression also a skew failure | No claim for the affected criterion. |

Native gets the same rows, reported beside embedded as a comparison. Compression is the only criterion that bears on overlap, with E04's limits; turnover does not add evidence for it. Report every process's medians, `T/(K−1)`, dual/serial, dual/sum, serial/sum and skew; do not pool restarts.

### Overhead sensitivity

Per process, take the median `elapsed_ns` of the six tiny `gfx` rows (`g0`) and six tiny `ptx` rows (`p0`) as rough per-launch overheads. Report whether the slower dual median is ≤ 0.8 × (`G + P − g0 − p0`), where `G` and `P` are the measured solo medians. It flags how far compression could come from sharing launch overhead. It **does not change any verdict**.

## Compared with E04

| | E04 | E05 |
| --- | --- | --- |
| Segment | about 11 ms, one per side per trial | about 0.35 ms, 12 dependent rows per burst |
| Seeds | fixed in advance | depend on the previous outputs |
| Measures | whether one dual pair finishes sooner than serial | also how much time each forced turnover can take |
| Bears on an idle hold | no | excludes fixed `d ≥ 2 ms` when turnover is positive |

E05 does not revisit E04's verdict or thresholds, and neither result corrects the other.

## Limits

- **No simultaneity claim.** A positive turnover result fits spatial overlap, work-conserving time slicing, or a single domain where premise 1 is false. Passing forced serial arms show this directly.
- **No per-context residency claim.** Nothing here observes which context or SMs hold work at any instant.
- **Narrow exclusion.** Only a dwell that is fixed, holds while the owner is idle, and lasts 2 ms or more. No statement about quantum length, preemption at dispatch boundaries or inside a running segment, or behaviour with long or saturating work.
- **Compression at this scale is weaker than E04's.** Submission, launch latency and completion wake-up are a large share of a 0.35 ms row, and a dual row can overlap those without overlapping execution. Solo costs need not add; `elapsed_ns` against serial and solo is a threshold, not a model.
- **Overhead can hide turnover.** Each bracket includes the host's CPU oracle, command recording and pipe traffic; if these push a row toward 2 ms, no positive is possible whatever the GPU does.
- **Skew measures submission, not execution overlap.**
- Clocks are recorded, not controlled. E04's [other limits](LAUNCH.md#tradeoffs-and-limits) about backends, code generation and MPS still apply; "native" is CUDA plus Vulkan, not CUDA plus OpenGL.

## To record at execution

Source snapshot and this record with checksums, commands, binary/PTX/SPIR-V hashes, environment, logs, and an independent check of seeds, outputs, gates and statistics. Retain partial output from a cut-off run. One attempt.

From `research/queue/`: `python3 -B bursts.py run OUTDIR` (empty `OUTDIR`), then `python3 -B bursts.py analyze OUTDIR`, which writes `OUTDIR/summary.json`. The job runs under E04's GPU gates, with `CUDA_VISIBLE_DEVICES` set to the full GPU UUID and `CUDA_LAUNCH_BLOCKING` removed. `OUTDIR` holds `provenance.json`, `status.json` and, per process, `<backend>/restart<r>.csv` (E04 columns), `.stderr` and `.timing.csv` (`index,block,arm,before_ns,after_ns`).
