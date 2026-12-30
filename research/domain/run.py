#!/usr/bin/env python3
"""E06-E08 collection driver. From the built directory: python3 run.py OUTDIR e06|e06b|e07|e08

One excluded conditioning process (base compute, blocks 0-1 of restart 0), then four
restarts of every condition of the study, each in a fresh ./host MODE ROUTE process.
A process runs blocks 0-7 of the E04 schedule of its restart (2 warm, 6 measured), so
all conditions of a restart see the same seeds. The condition list is rotated left by
the restart index. Rows are checked for shape only; analysis is separate. One attempt:
the first failure ends the run. CUDA_VISIBLE_DEVICES must be exactly the assigned GPU's
full UUID; CUDA_LAUNCH_BLOCKING is removed from the hosts' environment.
"""
import datetime
import importlib.util
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

QUEUE = Path(__file__).resolve().parent.parent / "queue"


def _queue_module(name):
    """Load a frozen ../queue module by path; this directory reuses its file names."""
    spec = importlib.util.spec_from_file_location("queue_" + name, QUEUE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A = _queue_module("analyze")
_shadowed = sys.modules.get("analyze")
sys.modules["analyze"] = A  # queue/run.py does `import analyze`
R = _queue_module("run")
if _shadowed is None:
    del sys.modules["analyze"]
else:
    sys.modules["analyze"] = _shadowed

STUDIES = {
    "e06": (("clock", "compute"), ("clock", "native"), ("base", "compute"), ("base", "native")),
    "e06b": (("clock", "compute"), ("clock", "same"), ("clock", "second"), ("clock", "native")),
    "e07": (("base", "compute"), ("base", "same"), ("base", "second"), ("base", "native")),
    "e08": (("wide", "compute"), ("wide", "native"), ("heavy", "compute"), ("heavy", "native")),
}
CONDITIONING = ("base", "compute")
RESTARTS = 4
BLOCKS = 8
WARMUP_BLOCKS = 2
ROUNDS = {"base": 1048576, "clock": 1048576, "wide": 65536, "heavy": 65536}  # both sides
# per active (gfx, ptx) side: outputs the host verifies, and words it emits
CHECKED = {"base": (1, 32), "clock": (772, 803), "wide": (65536, 4096), "heavy": (65536, 65536)}
WORDS = {"base": (1, 32), "clock": (772, 803), "wide": (256, 256), "heavy": (256, 256)}
REQUIRED = ("host", "base.vert.spv", "base.frag.spv", "clock.frag.spv", "wide.frag.spv",
            "base.ptx", "clock.ptx", "wide.ptx")


def process_order(study):
    """[(restart, mode, route)] in execution order; restart None is conditioning."""
    conditions = STUDIES[study]
    return [(None,) + CONDITIONING] + [
        (r,) + c for r in range(RESTARTS) for c in conditions[r:] + conditions[:r]]


def process_name(restart, mode, route):
    group = "conditioning" if restart is None else "restart%d" % restart
    return "%s/%s-%s" % (group, mode, route)


def schedule(restart):
    """[(block, arm, seed)] of one process."""
    if restart is None:
        return A.restart_schedule(0)[:WARMUP_BLOCKS * len(A.ARMS)]
    return A.restart_schedule(restart)[:BLOCKS * len(A.ARMS)]


def check_row(row, mode, block, arm, seed):
    """Raise ValueError unless row answers this request with the mode's shape."""
    rounds = ROUNDS[mode]
    want = (block, arm, seed, rounds, rounds)
    got = tuple(row[n] for n in ("block", "arm", "seed", "gfx_rounds", "ptx_rounds"))
    if got != want:
        raise ValueError("row %r does not match schedule %r" % (got, want))
    active = [lanes > 0 for lanes in A.CHECKED[arm]]
    checked = tuple(n * on for n, on in zip(CHECKED[mode], active))
    if (row["gfx_checked"], row["ptx_checked"]) != checked:
        raise ValueError("unverified outputs in block %d %s" % (block, arm))
    if len(row["words"]) != sum(n * on for n, on in zip(WORDS[mode], active)):
        raise ValueError("wrong word count in block %d %s" % (block, arm))
    if row["elapsed_ns"] <= 0:
        raise ValueError("non-positive elapsed_ns in block %d %s" % (block, arm))
    if not arm.startswith("dual") and row["skew_ns"] != 0:
        raise ValueError("skew on non-dual arm in block %d %s" % (block, arm))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Host(R.Host):
    """One ./host MODE ROUTE process."""

    def __init__(self, mode, route, csv_path):
        self.mode = mode
        self.argv = [R.HOST, mode, route]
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

    def trial(self, block, arm, seed):
        try:
            self.proc.stdin.write("%d %s %d\n" % (block, arm, seed))
            self.proc.stdin.flush()
        except OSError:
            raise R.Failure("host stopped accepting input")
        row = A.parse_row(self._line())
        self.rows += 1
        check_row(row, self.mode, block, arm, seed)

    def close(self, failed):
        status = super().close(failed)
        self.pump.join()  # the exited host's stdout is at end of file
        self.proc.stdout.close()
        return status


def run_process(out, status, restart, mode, route):
    name = process_name(restart, mode, route)
    csv_path = out / (name + ".csv")
    csv_path.parent.mkdir(exist_ok=True)
    record = {"name": name, "mode": mode, "route": route, "restart": restart,
              "clocks_before": R.clocks()}
    status["processes"].append(record)
    record["launched_utc"] = utc()
    launched = time.monotonic()
    host = Host(mode, route, csv_path)
    record["argv"] = host.argv
    failed = True
    try:
        host.header()
        record["ready_s"] = time.monotonic() - launched
        for request in schedule(restart):
            host.trial(*request)
        failed = False
    finally:
        record["exit"] = host.close(failed)
        record["ended_utc"] = utc()
        record["rows"] = host.rows
        for suffix in ("csv", "stderr"):
            record[suffix + "_sha256"] = R.hashlib.sha256(
                csv_path.with_suffix("." + suffix).read_bytes()).hexdigest()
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
    """Built directory plus the frozen queue sources this driver executes or was built from."""
    found = R.hashes()
    for pattern in R.HASHED[1:]:
        for path in sorted(QUEUE.glob(pattern)):
            found["../queue/" + path.name] = R.hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def execute(out, status):
    before = hashes()
    missing = [name for name in REQUIRED if name not in before]
    if missing:
        raise R.Failure("run from the built directory; missing %s" % ", ".join(missing))
    study = status["study"]
    order = process_order(study)
    R.write_json(out / "provenance.json", {
        "study": study,
        "sha256": before,
        "platform": platform.platform(), "python": platform.python_version(),
        "revision": R.command(["git", "rev-parse", "HEAD"]),
        "local_changes": R.command(["git", "status", "--porcelain", "--", "."]),
        "gxx": R.command(["g++", "--version"]),
        "protocol": {"master_seed": A.MASTER_SEED, "restarts": RESTARTS, "blocks": BLOCKS,
                     "warmup_blocks": WARMUP_BLOCKS,
                     "rounds": {m: ROUNDS[m] for m, _ in STUDIES[study]},
                     "conditions": STUDIES[study],
                     "order": [process_name(*p) for p in order]},
    })
    for process in order:
        if hashes() != before:
            raise R.Failure("binaries or sources changed during the run")
        run_process(out, status, *process)
    if hashes() != before:
        raise R.Failure("binaries or sources changed during the run")


def run(out, study):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit("run: %s is not empty; refusing to overwrite collected data" % out)
    os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
    status = {"study": study, "complete": False, "error": None, "processes": []}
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
        sys.exit("run: stopped: %s" % status["error"])


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in STUDIES:
        sys.exit("usage: python3 run.py OUTDIR e06|e06b|e07|e08")
    run(Path(sys.argv[1]), sys.argv[2])


if __name__ == "__main__":
    main()
