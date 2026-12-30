#!/usr/bin/env python3
"""E05: clock-free progress bound from dependent bursts of the E04 arms. From research/queue/:

    python3 bursts.py run OUTDIR       five pairs of fresh ./host processes
    python3 bursts.py analyze OUTDIR   validate everything, write OUTDIR/summary.json

Binary, PTX, backends, pair order and block/arm schedule are E04's. Each scheduled arm runs
as a burst of K dependent rows: the first takes the E04 seed, and each later seed is
computed from the previous row's outputs, so it cannot be sent before that row is back.
After the bursts, each process runs six alternating gfx, ptx solo pairs at 16 rounds (block 8,
seeds 1..12): validated, and used only for an overhead sensitivity report. Every row is
bracketed by host time.monotonic_ns (before writing the request, after reading the row) in
<process>.timing.csv; a row is valid only if after - before >= elapsed_ns >= skew_ns.
One attempt: a failed process ends the run.

Turnover is (after of the last row - before of the first) / (K - 1). Serial arms can pass
it: it bounds how long one side can keep exclusive ownership and shows no concurrency.
The dual submission-skew gate voids compression only, not turnover.
"""
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median

import analyze as A
import compare as C
import run as R

ROUNDS = (32768, 32768)  # (gfx, ptx), fixed: no calibration, no conditioning
BLOCKS = 8
WARMUP_BLOCKS = 2
K = 12  # rows per burst
TURNOVER_NS = 2000000  # primary: median mean interval strictly below this (bracket has CPU cost)
BURST_ROWS = BLOCKS * len(A.ARMS) * K
TINY_ROUNDS = (16, 16)
TINY_PAIRS = 6
ROWS = BURST_ROWS + 2 * TINY_PAIRS
DUAL = ("dual_gp", "dual_pg")
CRITERIA = ("turnover", "compression", "both")
TIMING_HEADER = "index,block,arm,before_ns,after_ns"
SCOPE = ("Host-clock turnover bound and elapsed-time comparison only. Forced serial arms can pass "
         "turnover too. It proves no concurrency and no preemption at dispatch boundaries.")


def process_order():
    """[(restart, backend)] in execution order: E04's pairs without conditioning."""
    return [p for p in C.process_order() if p[0] is not None]


def bursts(restart):
    """[(block, arm, first_seed)] of one process."""
    return [(block, arm, seed) for block in range(BLOCKS)
            for arm, seed in A.block_schedule(restart, block)]


def tiny_requests():
    """The trailing overhead rows, as full host requests."""
    return [(BLOCKS, ("gfx", "ptx")[i % 2], i + 1) + TINY_ROUNDS for i in range(2 * TINY_PAIRS)]


def next_seed(row):
    """rotl32(seed, 7) ^ graphics word ^ PTX lane 0 (active sides only) ^ 0x9e3779b9."""
    seed = row["seed"]
    value = ((seed << 7 | seed >> 25) & 0xffffffff) ^ 0x9e3779b9
    gfx, ptx = A.CHECKED[row["arm"]]
    if gfx:
        value ^= row["words"][0]
    if ptx:
        value ^= row["words"][gfx]
    return value


class Host(C.Host):
    """compare.Host with this study's round counts."""

    def __init__(self, backend, csv_path):
        self.argv = [R.HOST] + [str(n) for n in ROUNDS] + C.BACKENDS[backend]
        self.csv = open(csv_path, "x")
        with open(csv_path.with_suffix(".stderr"), "x") as errors:
            try:
                self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=errors, universal_newlines=True)
            except OSError:
                self.csv.close()
                raise
        self.lines = queue.Queue()
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()
        self.rows = 0


def drive(host, restart, timing):
    """Send every row of one process online, one row in flight at a time."""
    def bracketed(request, override=False):
        before = time.monotonic_ns()
        try:
            return host.trial(request, override)
        finally:  # a failed row keeps its bracket too; host.rows already counts a parsed one
            after = time.monotonic_ns()
            timing.write("%d,%d,%s,%d,%d\n" % ((bracketed.index,) + request[:2] + (before, after)))
            timing.flush()
            bracketed.index += 1

    bracketed.index = 0
    for block, arm, seed in bursts(restart):
        for _ in range(K):
            seed = next_seed(bracketed((block, arm, seed) + ROUNDS))
    for request in tiny_requests():
        bracketed(request, override=True)


def run_process(out, status, restart, backend):
    name = C.process_name(restart, backend)
    csv_path = out / (name + ".csv")
    timing_path = out / (name + ".timing.csv")
    record = {"name": name, "clocks_before": R.clocks()}
    status["processes"].append(record)
    with open(timing_path, "x") as timing:
        timing.write(TIMING_HEADER + "\n")
        host = Host(backend, csv_path)
        record["argv"] = host.argv
        failed = True
        try:
            host.header()
            drive(host, restart, timing)
            failed = False
        finally:
            record["exit"] = host.close(failed)
            record["rows"] = host.rows
            timing.flush()
            record["csv_sha256"] = C.sha256(csv_path)
            record["stderr_sha256"] = C.sha256(csv_path.with_suffix(".stderr"))
            record["timing_sha256"] = C.sha256(timing_path)
            try:
                record["clocks_after"] = R.clocks()
            except R.Failure as err:
                record["clocks_after"] = {"error": str(err)}
                if not failed:
                    raise
            finally:
                R.write_json(out / "status.json", status)
    if record["exit"] != 0:
        raise R.Failure("host exit status %d" % record["exit"])


def execute(out, status):
    hashes = R.hashes()
    missing = [name for name in C.REQUIRED if name not in hashes]
    if missing:
        raise R.Failure("run from the built directory; missing %s" % ", ".join(missing))
    R.write_json(out / "provenance.json", {
        "sha256": hashes,
        "platform": platform.platform(), "python": platform.python_version(),
        "revision": R.command(["git", "rev-parse", "HEAD"]),
        "local_changes": R.command(["git", "status", "--porcelain", "--", "."]),
        "gxx": R.command(["g++", "--version"]),
        "protocol": {"master_seed": A.MASTER_SEED, "pairs": A.RESTARTS, "blocks": BLOCKS,
                     "warmup_blocks": WARMUP_BLOCKS, "burst_rows": K, "gfx_rounds": ROUNDS[0],
                     "ptx_rounds": ROUNDS[1], "tiny_pairs": TINY_PAIRS,
                     "tiny_rounds": TINY_ROUNDS[0], "turnover_ns": TURNOVER_NS,
                     "order": [C.process_name(*p) for p in process_order()]},
    })
    for backend in C.BACKENDS:
        (out / backend).mkdir()
    for restart, backend in process_order():
        if R.hashes() != hashes:
            raise R.Failure("binaries or sources changed during the run")
        run_process(out, status, restart, backend)
    if R.hashes() != hashes:
        raise R.Failure("binaries or sources changed during the run")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit("bursts: %s is not empty; refusing to overwrite collected data" % out)
    os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
    status = {"complete": False, "error": None, "processes": []}
    try:
        execute(out, status)
        status["complete"] = True
    except (R.Failure, ValueError) as err:
        status["error"] = str(err)
    except Exception as err:  # OS and tool errors can quote private paths
        status["error"] = type(err).__name__
    except BaseException as err:
        status["error"] = type(err).__name__
        raise
    finally:
        R.write_json(out / "status.json", status)
    if status["error"] is not None:
        sys.exit("bursts: stopped: %s" % status["error"])


def check_rows(rows, restart):
    """Raise unless rows follow the schedule with every seed derived from the row before."""
    if len(rows) != ROWS:
        raise ValueError("%d rows, expected %d" % (len(rows), ROWS))
    plan = bursts(restart)
    for i, row in enumerate(rows[:BURST_ROWS]):
        block, arm, seed = plan[i // K]
        if i % K:
            seed = next_seed(rows[i - 1])
        A.check_row(row, block, arm, seed, *ROUNDS)
    for row, request in zip(rows[BURST_ROWS:], tiny_requests()):
        A.check_row(row, *request)


def read_timing(path, rows):
    """[(before_ns, after_ns)] matching the checked rows one to one."""
    lines = path.read_text().splitlines()
    if not lines or lines[0] != TIMING_HEADER:
        raise ValueError("bad or missing timing header")
    if len(lines) - 1 != len(rows):
        raise ValueError("%d timing rows for %d rows" % (len(lines) - 1, len(rows)))
    brackets = []
    previous = 0
    for i, (line, row) in enumerate(zip(lines[1:], rows)):
        fields = line.split(",")
        if len(fields) != 5 or fields[:3] != [str(i), str(row["block"]), row["arm"]]:
            raise ValueError("timing row %d does not match its CSV row" % i)
        before, after = A._uint(fields[3]), A._uint(fields[4])
        if not previous <= before < after:
            raise ValueError("timing row %d is not monotonic" % i)
        # the host's own intervals lie inside the bracket
        if not row["skew_ns"] <= row["elapsed_ns"] <= after - before:
            raise ValueError("timing row %d does not nest skew, elapsed and bracket" % i)
        previous = after
        brackets.append((before, after))
    return brackets


def process_metrics(rows, brackets):
    """Criteria, diagnostics and skew gate failures of one complete, checked process."""
    measured = [r for r in rows if WARMUP_BLOCKS <= r["block"] < BLOCKS]
    med = {arm: median(r["elapsed_ns"] for r in measured if r["arm"] == arm) for arm in A.ARMS}
    durations = {arm: [] for arm in A.ARMS}
    for start in range(0, BURST_ROWS, K):
        if rows[start]["block"] >= WARMUP_BLOCKS:
            durations[rows[start]["arm"]].append(brackets[start + K - 1][1] - brackets[start][0])
    burst_ns = {arm: median(durations[arm]) for arm in A.ARMS}

    failures = []
    shorter_solo = min(med["gfx"], med["ptx"])
    skew = {}
    for arm in DUAL:
        values = [r["skew_ns"] for r in measured if r["arm"] == arm]
        within = sum(10 * v < shorter_solo for v in values)
        skew[arm] = {"rows": len(values), "rows_over_limit": len(values) - within,
                     "median_ns": median(values), "max_ns": max(values)}
        if 20 * within < 19 * len(values):
            failures.append("%s: %d of %d rows have submission skew not below 10%% of the shorter "
                            "solo" % (arm, len(values) - within, len(values)))

    total = med["gfx"] + med["ptx"]
    tiny = {arm: median(r["elapsed_ns"] for r in rows[BURST_ROWS:] if r["arm"] == arm)
            for arm in ("gfx", "ptx")}
    fastest_serial = min(med["gp"], med["pg"])
    slowest_dual = max(med[arm] for arm in DUAL)
    # medians of integers are multiples of 0.5, so these comparisons are exact
    turnover = all(burst_ns[arm] < (K - 1) * TURNOVER_NS for arm in DUAL)
    compression = 5 * slowest_dual <= 4 * fastest_serial and 5 * slowest_dual <= 4 * total
    return {
        "turnover": turnover, "compression": compression, "both": turnover and compression,
        "interval_ns": {arm: burst_ns[arm] / (K - 1) for arm in A.ARMS},
        "tiny_medians_ns": tiny,
        # sensitivity only: the same 0.8 with per-row overhead taken out of the solo sum
        "compression_overhead_sensitivity":
            5 * slowest_dual <= 4 * (total - tiny["gfx"] - tiny["ptx"]),
        "medians_ns": med, "dual_over_serial": slowest_dual / fastest_serial,
        "dual_over_sum": slowest_dual / total,
        "serial_over_sum": {arm: med[arm] / total for arm in ("gp", "pg")},
        "solo_ratio": max(med["gfx"], med["ptx"]) / shorter_solo,
        "skew": skew, "skew_failures": failures,
    }


def analyze(outdir):
    outdir = Path(outdir)
    shared = []  # reasons that void both backends
    own = {b: [] for b in C.BACKENDS}
    skewed = {b: [] for b in C.BACKENDS}  # void compression only

    def guarded(reasons, name, fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
            reasons.append("%s: %s" % (name, err))
            return None

    def load(name):
        return json.loads((outdir / name).read_text())

    def check_hashes():
        hashes = load("provenance.json")["sha256"]
        if any(name not in hashes for name in C.REQUIRED):
            raise ValueError("binary or PTX hash missing")
        if not all(isinstance(v, str) and C.SHA256.fullmatch(v) for v in hashes.values()):
            raise ValueError("malformed source or binary hash")

    guarded(shared, "provenance.json", check_hashes)
    names = [C.process_name(*p) for p in process_order()]
    records = {}

    def check_status():
        status = load("status.json")
        records.update((p["name"], p) for p in status["processes"])
        if status["complete"] is not True or status["error"] is not None:
            raise ValueError("run incomplete: %s" % status["error"])
        if [p["name"] for p in status["processes"]] != names:
            raise ValueError("processes missing or out of order")

    guarded(shared, "status.json", check_status)

    def check_process(name, backend):
        record = records[name]
        if record["exit"] != 0:
            raise ValueError("host exit status %s" % record["exit"])
        if record["argv"][1:] != [str(n) for n in ROUNDS] + C.BACKENDS[backend]:
            raise ValueError("wrong host arguments")
        for end in ("clocks_before", "clocks_after"):
            C.check_clocks(record[end])
        for suffix, key in (("csv", "csv"), ("stderr", "stderr"), ("timing.csv", "timing")):
            if C.sha256(outdir / (name + "." + suffix)) != record[key + "_sha256"]:
                raise ValueError("%s changed since it was collected" % suffix)
        log = (outdir / (name + ".stderr")).read_text().splitlines()
        missing = [line for line in C.LOG_LINES if line not in log]
        if missing:
            raise ValueError("log lacks %r" % missing)
        backends = [line for line in log if line.startswith("host: backend=")]
        if len(backends) != 1 or not C.BACKEND_LINE[backend].fullmatch(backends[0]):
            raise ValueError("log does not show the %s backend" % backend)

    rows_of = {}
    metrics_of = {b: [] for b in C.BACKENDS}
    for restart, backend in process_order():
        name = C.process_name(restart, backend)
        reasons = own[backend]
        guarded(reasons, name, lambda: check_process(name, backend))
        rows = guarded(reasons, name, lambda: A._read_rows(outdir / (name + ".csv")))
        if rows is None:
            continue
        rows_of[backend, name] = rows
        before = len(reasons)
        guarded(reasons, name, lambda: check_rows(rows, restart))
        if len(reasons) != before:
            continue
        brackets = guarded(reasons, name,
                           lambda: read_timing(outdir / (name + ".timing.csv"), rows))
        if brackets is None:
            continue
        metrics = process_metrics(rows, brackets)
        skewed[backend].extend("%s: %s" % (name, f) for f in metrics["skew_failures"])
        metrics_of[backend].append(dict(restart=restart, **metrics))

    # exact output check of every parsed row, warm-ups included
    named = [(backend, name, row) for (backend, name), rows in rows_of.items() for row in rows
             if row["arm"] in A.CHECKED
             and (row["gfx_rounds"], row["ptx_rounds"]) in (ROUNDS, TINY_ROUNDS)
             and row["seed"] <= 0xffffffff]
    expected = A.expected_words([(r["arm"], r["seed"], r["gfx_rounds"], r["ptx_rounds"])
                                 for _, _, r in named])
    wrong = {b: [] for b in C.BACKENDS}
    for (backend, name, row), words in zip(named, expected):
        if row["words"] != words:
            wrong[backend].append((name, row))
    for backend, bad in wrong.items():
        if bad:
            own[backend].append("%d rows with wrong output words, first: %s block %d %s"
                                % (len(bad), bad[0][0], bad[0][1]["block"], bad[0][1]["arm"]))

    result = {}
    for backend in C.BACKENDS:
        reasons = shared + own[backend]
        void = {"turnover": reasons, "compression": reasons + skewed[backend]}
        void["both"] = void["compression"]
        counts = {c: None if void[c] else sum(m[c] for m in metrics_of[backend]) for c in CRITERIA}
        result[backend] = {
            "status": {c: "Inconclusive" if void[c] else "Valid" for c in CRITERIA},
            "restarts_meeting": counts,
            "every_restart": {c: None if n is None else n == A.RESTARTS
                              for c, n in counts.items()},
            "reasons": reasons, "skew_reasons": skewed[backend],
            "processes": metrics_of[backend]}
    return {"backends": result, "scope": SCOPE}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("run", "analyze"):
        sys.exit("usage: python3 bursts.py run|analyze OUTDIR")
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "run":
        run(out)
        return
    if not os.path.isdir(out):
        sys.exit("bursts: %s is not a directory" % out)
    text = json.dumps(analyze(out), indent=1)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
