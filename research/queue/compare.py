#!/usr/bin/env python3
"""E04: embedded PTX against native CUDA launch of the same PTX. From research/queue/:

    python3 compare.py run OUTDIR       conditioning, then five pairs of fresh ./host processes
    python3 compare.py analyze OUTDIR   validate everything, write OUTDIR/summary.json

First one conditioning process per backend (embedded, native): the eight E03 output
controls, then two blocks of the pair 0 schedule. It is validated and kept, but no
timing from it enters the verdict. Pair r then runs the E03 schedule of restart r in
both backends, embedded first for even r and native first for odd r. One attempt: a
failed process ends the run. CUDA_VISIBLE_DEVICES must be exactly the assigned GPU's
full UUID; CUDA_LAUNCH_BLOCKING is removed from the hosts' environment.
"""
import hashlib
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

import analyze as A
import run as R

ROUNDS = (1048576, 1048576)  # (gfx, ptx), fixed: no calibration
BACKENDS = {"embedded": [], "native": ["--native"]}  # name: extra host arguments
REQUIRED = ("host", "kernel.ptx")
LOG_LINES = ("host: uuid_match=1", "host: wrong_seed_rejected side=gfx",
             "host: wrong_seed_rejected side=ptx")
BACKEND_LINE = {  # exactly one per log
    "embedded": re.compile(r"host: backend=embedded launch=VK_NV_cuda_kernel_launch "
                           r"module=kernel\.ptx function=chain output=host_coherent wait=fence"),
    "native": re.compile(r"host: backend=native context=primary stream_flags=0x1 cuda_driver=\d+ "
                         r"module=kernel\.ptx function=chain output=mapped_pinned_host wait=poll"),
}
CONTRAST = "Candidate launch-path contrast"
SHA256 = re.compile(r"[0-9a-f]{64}")
CLOCK_FIELDS = len(R.SMI[1].split(","))  # one per --query-gpu name
SCOPE = ("Elapsed-time comparison only. It proves no concurrency and isolates no queue effect: "
         "the backends also differ in context, code generation, memory and synchronization.")


def process_order():
    """[(restart, backend)] in execution order; restart None is conditioning."""
    return [(None, b) for b in BACKENDS] + [
        (r, b) for r in range(A.RESTARTS)
        for b in (("embedded", "native") if r % 2 == 0 else ("native", "embedded"))]


def process_name(restart, backend):
    return backend + ("/conditioning" if restart is None else "/restart%d" % restart)


def requests(restart):
    """[(block, arm, seed, gfx_rounds, ptx_rounds)] of one process."""
    if restart is not None:
        return [r + ROUNDS for r in A.restart_schedule(restart)]
    pilot = A.pilot_protocol()  # its first requests are the controls, whatever is sent back
    controls = [next(pilot)]
    controls += [pilot.send(0) for _ in range(4 * len(A.CONTROL_ROUNDS) - 1)]
    return controls + requests(0)[:A.WARMUP_BLOCKS * len(A.ARMS)]


def check_rows(rows, restart):
    wanted = requests(restart)
    if len(rows) != len(wanted):
        raise ValueError("%d rows, expected %d" % (len(rows), len(wanted)))
    for row, request in zip(rows, wanted):
        A.check_row(row, *request)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_clocks(snapshot):
    """Raise unless snapshot is a successful, complete R.clocks() record of a non-MIG GPU."""
    lines = snapshot["output"].splitlines()
    values = [v.strip() for v in lines[-1].split(",")] if len(lines) == 2 else []
    if (snapshot["exit"] != 0 or len(values) != CLOCK_FIELDS or not all(values)
            or values[-1] not in ("Disabled", "[N/A]")):
        raise ValueError("incomplete clock snapshot")


class Host(R.Host):
    """run.Host with fixed rounds and a backend flag."""

    def __init__(self, backend, csv_path):
        self.argv = [R.HOST] + [str(n) for n in ROUNDS] + BACKENDS[backend]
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

    def close(self, failed):
        status = super().close(failed)
        self.pump.join()  # the exited host's stdout is at end of file
        self.proc.stdout.close()
        return status


def run_process(out, status, restart, backend):
    name = process_name(restart, backend)
    csv_path = out / (name + ".csv")
    record = {"name": name, "clocks_before": R.clocks()}
    status["processes"].append(record)
    host = Host(backend, csv_path)
    record["argv"] = host.argv
    failed = True
    try:
        host.header()
        for request in requests(restart):
            host.trial(request, override=request[3:] != ROUNDS)
        failed = False
    finally:
        record["exit"] = host.close(failed)
        record["rows"] = host.rows
        record["csv_sha256"] = sha256(csv_path)
        record["stderr_sha256"] = sha256(csv_path.with_suffix(".stderr"))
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
    missing = [name for name in REQUIRED if name not in hashes]
    if missing:
        raise R.Failure("run from the built directory; missing %s" % ", ".join(missing))
    R.write_json(out / "provenance.json", {
        "sha256": hashes,
        "platform": platform.platform(), "python": platform.python_version(),
        "revision": R.command(["git", "rev-parse", "HEAD"]),
        "local_changes": R.command(["git", "status", "--porcelain", "--", "."]),
        "gxx": R.command(["g++", "--version"]),
        "protocol": {"master_seed": A.MASTER_SEED, "pairs": A.RESTARTS, "blocks": A.BLOCKS,
                     "warmup_blocks": A.WARMUP_BLOCKS, "gfx_rounds": ROUNDS[0],
                     "ptx_rounds": ROUNDS[1],
                     "order": [process_name(*p) for p in process_order()]},
    })
    for backend in BACKENDS:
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
        sys.exit("compare: %s is not empty; refusing to overwrite collected data" % out)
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
        sys.exit("compare: stopped: %s" % status["error"])


def pair_flags(metrics):
    """Exact threshold tests of one restart_metrics result."""
    med = metrics["medians_ns"]
    total = med["gfx"] + med["ptx"]
    fast_dual = min(med["dual_gp"], med["dual_pg"])
    slow_serial = max(med["gp"], med["pg"])
    return {
        # slower dual / faster serial and / solo sum both <= 0.8 (E03 pass)
        "compressed": metrics["passes"],
        # faster dual / slower serial and / solo sum both >= 0.95
        "near_serial": 20 * fast_dual >= 19 * slow_serial and 20 * fast_dual >= 19 * total,
        "fast_dual_over_slow_serial": fast_dual / slow_serial,
        "fast_dual_over_sum": fast_dual / total,
    }


def pair_class(embedded, native):
    if not embedded["compressed"]:
        return "Embedded not replicated"
    if native["compressed"]:
        return "Both compress"
    return CONTRAST if native["near_serial"] else "Native intermediate"


def classify(pairs):
    compressed = sum(p["compressed"] for p in pairs)
    near = sum(p["near_serial"] for p in pairs)
    if compressed == len(pairs):
        return "compressed"
    if near == len(pairs):
        return "near serial or worse"
    return "intermediate" if compressed == near == 0 else "mixed"


def analyze(outdir):
    outdir = Path(outdir)
    reasons = []

    def guarded(name, fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
            reasons.append("%s: %s" % (name, err))
            return None

    def load(name):
        return json.loads((outdir / name).read_text())

    def check_hashes():
        hashes = load("provenance.json")["sha256"]
        if any(name not in hashes for name in REQUIRED):
            raise ValueError("binary or PTX hash missing")
        if not all(isinstance(v, str) and SHA256.fullmatch(v) for v in hashes.values()):
            raise ValueError("malformed source or binary hash")

    guarded("provenance.json", check_hashes)
    names = [process_name(*p) for p in process_order()]
    records = {}

    def check_status():
        status = load("status.json")
        records.update((p["name"], p) for p in status["processes"])
        if status["complete"] is not True or status["error"] is not None:
            raise ValueError("run incomplete: %s" % status["error"])
        if [p["name"] for p in status["processes"]] != names:
            raise ValueError("processes missing or out of order")

    guarded("status.json", check_status)

    def check_process(name, restart, backend):
        record = records[name]
        if record["exit"] != 0:
            raise ValueError("host exit status %s" % record["exit"])
        if record["argv"][1:] != [str(n) for n in ROUNDS] + BACKENDS[backend]:
            raise ValueError("wrong host arguments")
        for end in ("clocks_before", "clocks_after"):
            check_clocks(record[end])
        for suffix in ("csv", "stderr"):
            if sha256(outdir / (name + "." + suffix)) != record[suffix + "_sha256"]:
                raise ValueError("%s changed since it was collected" % suffix)
        log = (outdir / (name + ".stderr")).read_text().splitlines()
        missing = [line for line in LOG_LINES if line not in log]
        if missing:
            raise ValueError("log lacks %r" % missing)
        backends = [line for line in log if line.startswith("host: backend=")]
        if len(backends) != 1 or not BACKEND_LINE[backend].fullmatch(backends[0]):
            raise ValueError("log does not show the %s backend" % backend)

    rows_of = {}
    pairs = []
    metrics_of = {}
    for restart, backend in process_order():
        name = process_name(restart, backend)
        guarded(name, lambda: check_process(name, restart, backend))
        rows = guarded(name, lambda: A._read_rows(outdir / (name + ".csv")))
        if rows is None:
            continue
        rows_of[name] = rows
        before = len(reasons)
        guarded(name, lambda: check_rows(rows, restart))
        if restart is not None and len(reasons) == before:
            metrics = A.restart_metrics(rows)
            reasons.extend("%s: %s" % (name, f) for f in metrics.pop("failures"))
            metrics.update(pair_flags(metrics))
            del metrics["passes"]
            metrics_of[backend, restart] = metrics

    for r in range(A.RESTARTS):
        pair = {b: metrics_of[b, r] for b in BACKENDS if (b, r) in metrics_of}
        if len(pair) != len(BACKENDS):
            continue
        ratios = {}
        for arm in ("gfx", "ptx"):
            low, high = sorted(pair[b]["medians_ns"][arm] for b in BACKENDS)
            ratios[arm] = high / low
            # medians of integers are multiples of 0.5, so this comparison is exact
            if 10 * high > 11 * low:
                reasons.append("pair %d: %s solo medians differ by more than a factor of 1.10"
                               % (r, arm))
        outcome = pair_class(pair["embedded"], pair["native"])
        pairs.append(dict(restart=r, outcome=outcome, solo_ratio_across_backends=ratios, **pair))

    # exact output check of every parsed row; other round counts are reported above
    allowed = set(A.CONTROL_ROUNDS) | set(ROUNDS)
    named = [(name, row) for name, rows in rows_of.items() for row in rows
             if row["arm"] in A.CHECKED and {row["gfx_rounds"], row["ptx_rounds"]} <= allowed
             and row["seed"] <= 0xffffffff]
    expected = A.expected_words([(r["arm"], r["seed"], r["gfx_rounds"], r["ptx_rounds"])
                                 for _, r in named])
    bad = [(n, r) for (n, r), words in zip(named, expected) if r["words"] != words]
    if bad:
        reasons.append("%d rows with wrong output words, first: %s block %d %s"
                       % (len(bad), bad[0][0], bad[0][1]["block"], bad[0][1]["arm"]))

    classes = None
    if reasons:
        verdict = "Inconclusive"
    else:
        classes = {b: classify([p[b] for p in pairs]) for b in BACKENDS}
        outcomes = {p["outcome"] for p in pairs}
        verdict = outcomes.pop() if len(outcomes) == 1 else "Mixed"
    return {"verdict": verdict, "backends": classes, "reasons": reasons, "pairs": pairs,
            "scope": SCOPE}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("run", "analyze"):
        sys.exit("usage: python3 compare.py run|analyze OUTDIR")
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "run":
        run(out)
        return
    if not os.path.isdir(out):
        sys.exit("compare: %s is not a directory" % out)
    text = json.dumps(analyze(out), indent=1)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
