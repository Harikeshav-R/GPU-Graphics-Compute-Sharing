#!/usr/bin/env python3
"""E10 collection driver. From research/dose/ after the build: python3 -B run.py A|B OUTDIR

Restarts 0-3, each a fresh ./host, then one fresh ./probe process (diagnostic only). The
whole schedule is written to schedule.json before the first launch. job_index: A=0, B=1.
Fixed work on every row: width 256, 1024 blocks, 59155 gfx and 38568 PTX rounds, deferred;
shared is the dose in bytes.

Restart r draws from random.Random(10000 + 100*job_index + r), in this order:
  1. 24 conditioning rows i: seed = getrandbits(32); arm dual_gp, dose (0, 49152)[i % 2].
  2. for contrast in (24576, 40960, 49152), for arm in (gfx ptx gp pg dual_gp dual_pg):
     warm = [True, False]; shuffle(warm); measured = [True]*4 + [False]*4;
     shuffle(measured). warm + measured says, for cycles 0-9, whether that pair runs the
     treatment (contrast) before the control (dose 0).
  3. for cycle 0-9: shuffle the 18 (contrast, arm) pairs listed in the order of step 2;
     then for each pair, seed = getrandbits(32), shared by its two adjacent rows.
Cycles 0-1 are warm-up, 2-9 measured.

The probe draws from random.Random(10000 + 100*job_index + 4): for cycle 0-3,
seed = getrandbits(32), then ptx rows at doses (0, 49152, 24576, 40960) rotated left by
the cycle.

One attempt: the first restart failure ends the run. A probe failure is recorded under
status["probe"] and does not invalidate the restarts. CUDA_VISIBLE_DEVICES must be exactly
the assigned GPU's full UUID; CUDA_LAUNCH_BLOCKING is removed from the hosts' environment.
"""
import hashlib
import importlib.util
import os
import platform
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pressure_run", HERE.parent / "pressure" / "run.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
A, D, R = P.A, P.D, P.R  # frozen ../queue analyze, ../domain run and ../queue run

JOBS = {"A": 0, "B": 1}
RESTARTS = 4
CYCLES = 10
WARMUP_CYCLES = 2
CONDITIONING_ROWS = 24
CONDITIONING_LABEL = 100
CONDITIONING_ARM = "dual_gp"
CONTROL = 0
CONTRASTS = (24576, 40960, 49152)
PRIMARY = 49152
PROBE_DOSES = (0, 49152, 24576, 40960)
PROBE_CYCLES = 4
WIDTH = 256
BLOCKS = 1024
GFX_ROUNDS = 59155
PTX_ROUNDS = 38568
PATH = "deferred"

LOG_FIELDS = ("index", "phase", "cycle", "pair", "position", "contrast", "order", "block",
              "arm", "seed", "shared")
LOG_HEADER = ",".join(LOG_FIELDS) + ",sent_ns,received_ns"
REQUIRED = ("host", "wide.ptx", "../domain/wide.frag.spv", "../domain/base.vert.spv")
OUTSIDE = ("../domain/run.py", "../domain/wide.cu", "../domain/wide.frag.spv",
           "../domain/base.vert.spv")


def _rng_seed(job_index, process):
    return 10000 + 100 * job_index + process


def _row(index, phase, block, arm, seed, shared, cycle=None, pair=None, position=None,
         contrast=None, order=None):
    return {"index": index, "phase": phase, "cycle": cycle, "pair": pair, "position": position,
            "contrast": contrast, "order": order, "block": block, "arm": arm, "seed": seed,
            "width": WIDTH, "blocks": BLOCKS, "gfx_rounds": GFX_ROUNDS,
            "ptx_rounds": PTX_ROUNDS, "path": PATH, "shared": shared}


def restart_schedule(job_index, restart):
    """Rows of one restart process in execution order."""
    rng = random.Random(_rng_seed(job_index, restart))
    rows = [_row(i, "conditioning", CONDITIONING_LABEL + i, CONDITIONING_ARM, rng.getrandbits(32),
                 (CONTROL, PRIMARY)[i % 2]) for i in range(CONDITIONING_ROWS)]
    pairs = [(contrast, arm) for contrast in CONTRASTS for arm in A.ARMS]
    treatment_first = {}
    for key in pairs:
        warm = [True, False]
        rng.shuffle(warm)
        measured = [True] * 4 + [False] * 4
        rng.shuffle(measured)
        treatment_first[key] = warm + measured
    for cycle in range(CYCLES):
        phase = "warmup" if cycle < WARMUP_CYCLES else "measured"
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        for pair, (contrast, arm) in enumerate(shuffled):
            seed = rng.getrandbits(32)
            first = treatment_first[contrast, arm][cycle]
            order = "treatment_first" if first else "control_first"
            doses = (contrast, CONTROL) if first else (CONTROL, contrast)
            for position, dose in enumerate(doses):
                rows.append(_row(len(rows), phase, cycle, arm, seed, dose, cycle=cycle, pair=pair,
                                 position=position, contrast=contrast, order=order))
    return rows


def probe_schedule(job_index):
    """Rows of the probe process; index is the probe's zero-based trial."""
    rng = random.Random(_rng_seed(job_index, RESTARTS))
    rows = []
    for cycle in range(PROBE_CYCLES):
        seed = rng.getrandbits(32)
        for dose in PROBE_DOSES[cycle:] + PROBE_DOSES[:cycle]:
            rows.append(_row(len(rows), "probe", cycle, "ptx", seed, dose, cycle=cycle))
    return rows


def schedule(job):
    job_index = JOBS[job]
    return {"study": "e10", "job": job, "job_index": job_index,
            "restarts": [{"restart": r, "rng_seed": _rng_seed(job_index, r),
                          "rows": restart_schedule(job_index, r)} for r in range(RESTARTS)],
            "probe": {"rng_seed": _rng_seed(job_index, RESTARTS),
                      "rows": probe_schedule(job_index)}}


def request(row):
    """The host's stdin fields."""
    return tuple(row[name] for name in P.REQUEST)


class Host(P.Host):
    """One ./host or ./probe process."""

    def __init__(self, binary, csv_path):
        self.argv = [binary]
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


def run_process(out, status, name, binary, rows, extra=()):
    """Feed rows to a fresh binary, keeping its CSV, stderr and a timed request log."""
    csv_path = out / (name + ".csv")
    record = {"name": name, "clocks_before": R.clocks()}
    status["processes"].append(record)
    record["launched_utc"] = D.utc()
    launched = time.monotonic()
    with open(out / (name + ".log.csv"), "x") as log:
        log.write(LOG_HEADER + "\n")
        host = Host(binary, csv_path)
        record["argv"] = host.argv
        failed = True
        try:
            host.header()
            record["ready_s"] = time.monotonic() - launched
            for row in rows:
                fields = ["" if row[n] is None else str(row[n]) for n in LOG_FIELDS]
                sent, received = time.monotonic_ns(), ""
                try:
                    host.trial(request(row))
                    received = time.monotonic_ns()
                finally:  # a failed request is logged without a receive time
                    log.write(",".join(fields + [str(sent), str(received)]) + "\n")
                    log.flush()
            failed = False
        finally:
            record["exit"] = host.close(failed)
            record["ended_utc"] = D.utc()
            record["rows"] = host.rows
            log.flush()
            for suffix in ("csv", "stderr", "log.csv") + tuple(extra):
                path = out / (name + "." + suffix)
                if path.is_file():
                    record[suffix + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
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


def hashes():
    """Built directory plus the frozen sources it was built from or executes."""
    found = D.hashes()  # this directory and ../queue
    paths = [Path("probe"), Path("host.patch")] + [Path(name) for name in OUTSIDE]
    for pattern in ("*.py", "*.sh", "*.cpp", "*.hpp"):
        paths += sorted(Path("..", "pressure").glob(pattern))
    for path in paths:
        if path.is_file():
            found[path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def _error(err):
    # OS and tool errors can quote private paths
    return str(err) if isinstance(err, (R.Failure, ValueError)) else type(err).__name__


def execute(out, status, plan):
    before = hashes()
    missing = [name for name in REQUIRED if name not in before]
    if missing:
        raise R.Failure("run from the built directory; missing %s" % ", ".join(missing))
    R.write_json(out / "schedule.json", plan)
    R.write_json(out / "provenance.json", {
        "study": "e10", "job": plan["job"], "job_index": plan["job_index"],
        "sha256": before,
        "schedule_sha256": hashlib.sha256((out / "schedule.json").read_bytes()).hexdigest(),
        "platform": platform.platform(), "python": platform.python_version(),
        "revision": R.command(["git", "rev-parse", "HEAD"]),
        "local_changes": R.command(["git", "status", "--porcelain", "--", "."]),
        "gxx": R.command(["g++", "--version"]),
        "protocol": {"restarts": RESTARTS, "cycles": CYCLES, "warmup_cycles": WARMUP_CYCLES,
                     "conditioning_rows": CONDITIONING_ROWS, "contrasts": CONTRASTS,
                     "probe_cycles": PROBE_CYCLES, "probe_doses": PROBE_DOSES, "width": WIDTH,
                     "blocks": BLOCKS, "gfx_rounds": GFX_ROUNDS, "ptx_rounds": PTX_ROUNDS,
                     "path": PATH},
    })

    def unchanged():
        if hashes() != before:
            raise R.Failure("binaries or sources changed during the run")

    for entry in plan["restarts"]:
        unchanged()
        run_process(out, status, "restart%d" % entry["restart"], R.HOST, entry["rows"])
    unchanged()
    status["complete"] = True
    R.write_json(out / "status.json", status)

    try:
        if "probe" not in before:
            raise R.Failure("probe was not built")
        unchanged()
        os.environ["E10_PROBE"] = str(out / "probe.blocks.csv")
        run_process(out, status, "probe", "./probe", plan["probe"]["rows"], ("blocks.csv",))
        unchanged()
        status["probe"]["complete"] = True
    except Exception as err:
        status["probe"]["error"] = _error(err)
    finally:
        os.environ.pop("E10_PROBE", None)


def run(out, job):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit("run: %s is not empty; refusing to overwrite collected data" % out)
    for name in ("CUDA_LAUNCH_BLOCKING", "E10_PROBE"):
        os.environ.pop(name, None)
    status = {"study": "e10", "job": job, "complete": False, "error": None,
              "probe": {"complete": False, "error": None}, "processes": []}
    try:
        execute(out, status, schedule(job))
    except Exception as err:
        status["error"] = _error(err)
    except BaseException as err:
        status["error"] = type(err).__name__
        raise
    finally:
        R.write_json(out / "status.json", status)
    if status["error"] is not None:
        sys.exit("run: stopped: %s" % status["error"])
    if status["probe"]["error"] is not None:
        print("run: probe diagnostic failed: %s" % status["probe"]["error"], file=sys.stderr)


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in JOBS:
        sys.exit("usage: python3 -B run.py A|B OUTDIR")
    run(Path(sys.argv[2]), sys.argv[1])


if __name__ == "__main__":
    main()
