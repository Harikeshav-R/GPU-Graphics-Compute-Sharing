# E05 — how fine can graphics and compute alternate?

**2026-12-30 UTC · Outcome: embedded Combined; native fast turnover without compression ([outcomes](#outcomes)).** Preregistered 2026-12-29, before any E05 data; the record as submitted is [`BURSTS.submitted.md`](queue/data/e05-attempt1/BURSTS.submitted.md), and the sections from [Question](#question) on are that preregistration. Follows [E04](LAUNCH.md). Runner: [`queue/bursts.py`](queue/bursts.py). One job, five process pairs, within existing authorization and [OSC policy](OSC.md).

## Outcomes

### Attempt 1

One job, no retry: OSC Ascend `debug-nextgen`, one A100-PCIE-40GB, driver 580.95.05, built with CUDA 12.6, submitted 2026-12-30T00:08:34Z, completed, exit 0, 14 s. All 10 processes exited 0 in the preregistered order with 588 rows each. Evidence: [`data/e05-attempt1`](queue/data/e05-attempt1/SHA256SUMS), [commands](queue/data/e05-attempt1/commands.txt), [pre-submission record](queue/data/e05-attempt1/presubmit.txt), [environment](queue/data/e05-attempt1/env.txt), [job log](queue/data/e05-attempt1/job.log), [run status](queue/data/e05-attempt1/out/status.json), [summary](queue/data/e05-attempt1/out/summary.json).

Source identity is revision `e6359bc` plus the uncommitted staged snapshot, `source.tar.gz`, listed in [`manifest.sha256`](queue/data/e05-attempt1/manifest.sha256). SHA-256:

| Artifact | SHA-256 |
| --- | --- |
| `source.tar.gz` | `80258900f8ff2509b8213f08cb1d8106e948558f7769c66d50fc1d49c268232b` |
| `SHA256SUMS` | `efc3c6c09ea33ab05a96a650e2da27c2903f35fdf6d90bc3b65ef0a29443158b` |
| `out/summary.json` | `1fbe547c729a2a41d7eafdf0016aa2cdc87ea188baf16dc3226267c2d0d5d436` |
| `BURSTS.submitted.md` | `24ad37a9e7e101a8229fd76d28b5cffb5bda2fcd48d4da5d63d9f68d95e6eb12` |
| `bursts.py` | `1ac46d2a7fdcbc8d5485655ddc9e37c3fbf744548c1573eba0c1e87da9883081` |
| `host` | `c82bbcb703b36e46f8c33922f700d1f6e01d5cdcb8c881c5911d754d12af3a45` |
| `kernel.ptx` | `957618b74c279c93519794d2b4ffd7ba4ceb2eac380eacc8c0af869c929f7a22` |
| `quad.vert.spv` | `4f1297aa4b0f738d59bbb7bf6a9c68ad1a3c418bc7636f1e2ccee1bbf9f2c4cb` |
| `chain.frag.spv` | `4546066fa5ad27aa0f48169e9cc48afc4e32d7bd307727114881326f5565d80a` |
| `independent/e05.py` | `006999ff834358e98f4a28dc03065dcf7c55a09225bf53a3205c33279ac68bad` |
| `independent/e05-attempt1.json` | `d8a2edbbd7efb038879021277f5b717a163b266198766c00fd2d5d61fbb5d526` |

### Verdict

[Observation] Both backends are valid and meet the skew gate. Ranges over the five per-restart values; `G`, `P`, serial and dual are medians of host `elapsed_ns` in µs, and `T/11` is the preregistered median burst bound in ms.

| Measure | Embedded | Native |
| --- | --- | --- |
| Fast turnover (< 2 ms) | **5/5** | **5/5** |
| Compression | **5/5** | **0/5** |
| `gfx` (`G`), µs | 394–460 | 378.5–379.2 |
| `ptx` (`P`), µs | 370–429 | 346.7–346.9 |
| `gp` / `pg`, µs | 762–777 / 762–778 | 1029–1043 / 1024–1025 |
| `dual_gp` / `dual_pg`, µs | 394–410 / 398–404 | 1029 / 1014 |
| `T/11`, dual orders, ms | 0.82–0.90 | 1.48–1.51 |
| `T/11`, forced serial `gp`/`pg`, ms | 1.23–1.34 | 1.49–1.53 |
| Slower dual / faster serial | 0.522–0.530 | 1.004–1.005 |
| Slower dual / (`G`+`P`) | 0.448–0.530 | 1.417–1.419 |
| Serial / (`G`+`P`) | 0.858–1.007 | 1.412–1.437 |
| Solo ratio within a process | 1.055–1.074 | 1.091–1.094 |

**Claim.** Embedded is **Combined**. On this stack, under an exclusive two-domain hypothesis, the median of burst upper bounds `T/11` was below 2 ms in each dual order and restart: no fixed idle-holding dwell of 2 ms or more. Separately, the embedded dual rows finished materially sooner than its serial rows and solo sum. Native, a comparison, met the turnover criterion and not compression.

**Turnover is not evidence of concurrency.** The forced serial arms `gp` and `pg` also pass the 2 ms bound in every restart on both backends, with no overlap at all, and so does native, whose dual rows took as long as its serial ones. Only compression bears on overlap, with [E04's limits](LAUNCH.md#tradeoffs-and-limits): it does not prove simultaneous instruction issue or SM co-residency, identify the cause of the backend difference, or show that native work was time-sliced.

Solo and serial costs are not assumed to add. Native two-sided rows cost about 300 µs more than `G`+`P`, serial and dual alike. [Inference] This fits about 0.15 ms per context switch, as suggested in E04.

### Cross-backend solo ratios and overhead sensitivity

Computed by hand, not in `summary.json`, and not gated. Larger over smaller solo median per pair; embedded was the larger every time.

| Restart | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| `gfx` | 1.214 | 1.051 | 1.049 | 1.044 | 1.042 |
| `ptx` | 1.236 | 1.088 | 1.083 | 1.066 | 1.065 |

The tiny 16-round rows had medians of 33–44 µs embedded and 162–179 µs native. With them subtracted, slower dual / (`G`+`P`−`g0`−`p0`) was 0.485–0.589 embedded (≤ 0.8 in 5/5) and 2.60–2.67 native (0/5). **These are not pure launch-overhead estimates:** the trailer alternates `gfx` and `ptx`, so its rows (all but possibly the first) follow work in the other domain and may include a handoff. [Inference] That would explain the large native values. The sensitivity therefore neither confirms nor refutes that embedded compression exceeds shared launch overhead.

### Anomalies

- [Observation] Embedded restart 0, the first process of the job, has two timing regimes. Early blocks took about 1010–1036 µs serial, 525–540 µs dual and 490–540 µs solo; around blocks 4–5, inside the measured blocks, they dropped to about 762, 394 and 370–395 µs. This raises its solo medians and cross-backend ratios and explains its serial / (`G`+`P`) of 0.858. Dual/serial is about 0.52 in both regimes. The SM clock read 690 MHz before this process and 1410 MHz at every later record. [Inference] A clock ramp is a likely cause.
- [Observation] Stalls recur at fixed graphics-submission counts: embedded at the 240th submission in all five restarts (3.1–5.7 ms) and at the 358th in four (1.2–1.8 ms); native at the 480th, the last burst row, in all five (3.3–3.6 ms). No arm's median `T/11` reached 2 ms. Cause unknown.
- [Observation] Skew reached 3.1 ms, but at most 2 of 72 rows per dual order per process were over the limit (3 allowed). Median skew was about 10 µs embedded and 13 µs native.
- [Observation] Per row, the host bracket exceeded `elapsed_ns` by a median of about 350 µs, a large share of each `T/11`.

### Independent check

A separate checker ([`e05.py`](queue/independent/e05.py), [result](queue/independent/e05-attempt1.json), [digests](queue/independent/e05-attempt1.sha256)) reports no problems and agrees with `summary.json` in all 278 compared values. It replayed all 160,380 output words in 5,880 rows, chained seeds included, and checked order, exit codes, row counts, timing brackets, log lines, hashes and MIG records. Its expected log strings come from the implementation source, and `SHA256SUMS` does not list `summary.json` ([`analysis.sha256`](queue/data/e05-attempt1/analysis.sha256) does).

### Reproduction

From `research/queue/`; needs Python 3 and a C++17 compiler, no GPU. The first block re-runs the submitted analyzer on a copy of the data, the second the independent checker:

```sh
tmp=$(mktemp -d)
tar xzf data/e05-attempt1/source.tar.gz -C "$tmp"
cp -R data/e05-attempt1/out "$tmp/out"
(cd "$tmp" && python3 -B bursts.py analyze out && shasum -a 256 out/summary.json)
```

```sh
cd independent && python3 -B e05.py ../data/e05-attempt1 | shasum -a 256
```

The digests should be those of `out/summary.json` and `independent/e05-attempt1.json` above. The collection commands, including the build and `sbatch ... job.sh e05`, are in [`commands.txt`](queue/data/e05-attempt1/commands.txt).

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
