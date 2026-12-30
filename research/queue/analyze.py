#!/usr/bin/env python3
"""E03 protocol and analysis. Usage: python3 analyze.py OUTDIR

Validates every file in OUTDIR against the deterministic protocol, recomputes
every output word, applies the preregistered verdict, writes OUTDIR/summary.json.
Output words are recomputed by oracle.cpp, built once per run with $CXX (or c++).
run.py drives the host with the same protocol functions.
"""
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from statistics import median

HEADER = "block,arm,seed,gfx_rounds,ptx_rounds,elapsed_ns,skew_ns,gfx_checked,ptx_checked,words"
ARMS = ("gfx", "ptx", "gp", "pg", "dual_gp", "dual_pg")
# (gfx, ptx) lanes each arm must verify
CHECKED = {"gfx": (1, 0), "ptx": (0, 32), "gp": (1, 32), "pg": (1, 32),
           "dual_gp": (1, 32), "dual_pg": (1, 32)}
MASTER_SEED = 42
RESTARTS = 5
BLOCKS = 12
WARMUP_BLOCKS = 2
GFX_SEED_XOR = 0x80000000
CONTROL_ROUNDS = (16, 1024)
CAL_START = 16
CAL_DOUBLINGS = 24
CAL_RUNS = 7
CAL_WARMUPS = 2
CAL_WINDOW = (8000000, 16000000)
_M64 = (1 << 64) - 1
_M32 = 0xffffffff


class CalibrationError(Exception):
    pass


class SplitMix64:
    def __init__(self, state):
        self.state = state & _M64

    def next(self):
        self.state = (self.state + 0x9e3779b97f4a7c15) & _M64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & _M64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & _M64
        return z ^ (z >> 31)


def _out(state):
    return SplitMix64(state).next()


def _key(restart, block):
    return _out(_out(MASTER_SEED + restart) + block)


def block_schedule(restart, block):
    """[(arm, seed)] in execution order."""
    key = _key(restart, block)
    rng = SplitMix64(key)
    order = list(ARMS)
    for i in range(len(order) - 1, 0, -1):
        j = rng.next() % (i + 1)
        order[i], order[j] = order[j], order[i]
    return [(arm, _out(key + 1 + ARMS.index(arm)) & _M32) for arm in order]


def restart_schedule(restart):
    """[(block, arm, seed)] for one study process."""
    return [(block, arm, seed) for block in range(BLOCKS)
            for arm, seed in block_schedule(restart, block)]


def pilot_protocol():
    """Yield (block, arm, seed, gfx_rounds, ptx_rounds); send back elapsed_ns.

    Returns the locked (gfx_rounds, ptx_rounds). Controls come first (block 0),
    then calibration of ptx and gfx, where block is the doubling step.
    """
    seeds = SplitMix64(_key(RESTARTS, 0))
    for arm in ("ptx", "gfx"):
        for seed in [seeds.next() & _M32 for _ in range(2)]:
            for rounds in CONTROL_ROUNDS:
                yield 0, arm, seed, rounds, rounds
    locked = {"gfx": CAL_START, "ptx": CAL_START}
    for arm in ("ptx", "gfx"):
        for step in range(CAL_DOUBLINGS + 1):
            locked[arm] = CAL_START << step
            times = []
            for _ in range(CAL_RUNS):
                elapsed = yield step, arm, seeds.next() & _M32, locked["gfx"], locked["ptx"]
                times.append(elapsed)
            mid = median(times[CAL_WARMUPS:])
            if CAL_WINDOW[0] <= mid <= CAL_WINDOW[1]:
                break
            if mid > CAL_WINDOW[1]:
                raise CalibrationError("%s calibration skipped the window at %d rounds (%d ns)"
                                       % (arm, locked[arm], mid))
        else:
            raise CalibrationError("%s calibration hit the doubling cap" % arm)
    return locked["gfx"], locked["ptx"]


@lru_cache(maxsize=None)
def _oracle_binary():
    build = tempfile.mkdtemp(prefix="e03-oracle-")
    atexit.register(shutil.rmtree, build, True)
    binary = os.path.join(build, "oracle")
    source = Path(__file__).resolve().with_name("oracle.cpp")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", str(source), "-o", binary],
                   check=True)
    return binary


def expected_words(trials):
    """trials: [(arm, seed, gfx_rounds, ptx_rounds)] -> [[word, ...]], gfx first."""
    lanes = {}  # rounds -> {x0: None}
    wanted = []
    for arm, seed, gfx_rounds, ptx_rounds in trials:
        gfx, ptx = CHECKED[arm]
        keys = [(gfx_rounds, seed ^ GFX_SEED_XOR)] if gfx else []
        keys += [(ptx_rounds, (seed + lane) & _M32) for lane in range(ptx)]
        for rounds, x0 in keys:
            lanes.setdefault(rounds, {})[x0] = None
        wanted.append(keys)
    order = [(rounds, x0) for rounds, x0s in lanes.items() for x0 in x0s]  # grouped by rounds
    done = subprocess.run([_oracle_binary()], input="".join("%d %d\n" % k for k in order),
                          stdout=subprocess.PIPE, universal_newlines=True, check=True)
    words = [int(w) for w in done.stdout.split()]
    if len(words) != len(order):
        raise ValueError("oracle returned %d words for %d lanes" % (len(words), len(order)))
    value = dict(zip(order, words))
    return [[value[k] for k in keys] for keys in wanted]


def _uint(text):
    if not (text.isascii() and text.isdigit()):
        raise ValueError("not an unsigned decimal: %r" % text)
    return int(text)


def parse_row(line):
    f = line.split(",")
    if len(f) != 10:
        raise ValueError("expected 10 fields: %r" % line)
    row = dict(zip(HEADER.split(","), f))
    for name in row:
        if name == "words":
            row[name] = [_uint(w) for w in row[name].split(":")]
        elif name != "arm":
            row[name] = _uint(row[name])
    return row


def check_row(row, block, arm, seed, gfx_rounds, ptx_rounds):
    """Raise ValueError unless row answers this request with all lanes checked."""
    want = (block, arm, seed, gfx_rounds, ptx_rounds)
    got = tuple(row[n] for n in ("block", "arm", "seed", "gfx_rounds", "ptx_rounds"))
    if got != want:
        raise ValueError("row %r does not match schedule %r" % (got, want))
    if (row["gfx_checked"], row["ptx_checked"]) != CHECKED[arm]:
        raise ValueError("unverified lanes in block %d %s" % (block, arm))
    if len(row["words"]) != sum(CHECKED[arm]):
        raise ValueError("wrong word count in block %d %s" % (block, arm))
    if row["elapsed_ns"] <= 0:
        raise ValueError("non-positive elapsed_ns in block %d %s" % (block, arm))
    if not arm.startswith("dual") and row["skew_ns"] != 0:
        raise ValueError("skew on non-dual arm in block %d %s" % (block, arm))


def _read_rows(path):
    lines = path.read_text().splitlines()
    if not lines or lines[0] != HEADER:
        raise ValueError("bad or missing header")
    return [parse_row(line) for line in lines[1:]]


def _check_pilot(rows):
    gen = pilot_protocol()
    request = next(gen)
    for i, row in enumerate(rows):
        check_row(row, *request)
        try:
            request = gen.send(row["elapsed_ns"])
        except StopIteration as stop:
            if i != len(rows) - 1:
                raise ValueError("rows after calibration finished")
            return stop.value
    raise ValueError("pilot is incomplete")


def _check_restart(rows, restart, gfx_rounds, ptx_rounds):
    schedule = restart_schedule(restart)
    if len(rows) != len(schedule):
        raise ValueError("%d rows, expected %d" % (len(rows), len(schedule)))
    for row, request in zip(rows, schedule):
        check_row(row, *request, gfx_rounds, ptx_rounds)


def restart_metrics(rows):
    """Medians, ratios, validity failures and pass flag of one complete restart."""
    measured = [r for r in rows if r["block"] >= WARMUP_BLOCKS]
    med = {arm: median(r["elapsed_ns"] for r in measured if r["arm"] == arm) for arm in ARMS}
    skews = [r["skew_ns"] for r in measured if r["arm"].startswith("dual")]
    g, p = med["gfx"], med["ptx"]
    total = g + p
    fastest_serial = min(med["gp"], med["pg"])
    slowest_dual = max(med["dual_gp"], med["dual_pg"])
    failures = []
    for name, value in (("gfx", g), ("ptx", p)):
        if not 5000000 <= value <= 25000000:
            failures.append("%s solo outside 5-25 ms" % name)
    if max(g, p) > 2 * min(g, p):
        failures.append("solo ratio above 2")
    for name in ("gp", "pg"):
        if 10 * abs(med[name] - total) > total:
            failures.append("%s not within 10%% of solo sum" % name)
    if 10 * max(skews) >= min(g, p):
        failures.append("dual submission skew not below 10% of min solo")
    # medians of integers are multiples of 0.5, so these comparisons are exact
    passes = 5 * slowest_dual <= 4 * fastest_serial and 5 * slowest_dual <= 4 * total
    return {"medians_ns": med, "dual_over_serial": slowest_dual / fastest_serial,
            "dual_over_sum": slowest_dual / total, "max_skew_ns": max(skews),
            "median_skew_ns": median(skews), "failures": failures, "passes": passes}


def analyze(outdir):
    outdir = Path(outdir)
    reasons = []

    def guarded(name, fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, AttributeError, CalibrationError) as err:
            reasons.append("%s: %s" % (name, err))
            return None

    def load(name):
        return json.loads((outdir / name).read_text())

    def check_status():
        status = load("status.json")
        if status["complete"] is not True or status["error"] is not None:
            raise ValueError("run incomplete: %s" % status["error"])
        got = [(p["name"], p["exit"]) for p in status["processes"]]
        if got != [("pilot", 0)] + [("restart%d" % r, 0) for r in range(RESTARTS)]:
            raise ValueError("unexpected process list %r" % got)

    guarded("status.json", check_status)
    files = {}
    pilot = guarded("pilot.csv", lambda: _read_rows(outdir / "pilot.csv"))
    locked = None
    if pilot is not None:
        files["pilot.csv"] = pilot
        locked = guarded("pilot.csv", lambda: _check_pilot(pilot))
    lock = guarded("lock.json", lambda: load("lock.json"))

    def check_lock():
        if locked is not None and (lock["gfx_rounds"], lock["ptx_rounds"]) != locked:
            raise ValueError("locked counts differ from the pilot calibration")
        if "host" not in lock["sha256"] or lock["sha256"] != load("provenance.json")["sha256"]:
            raise ValueError("binary/source hashes missing or changed")

    if lock is not None:
        guarded("lock.json", check_lock)

    restarts = []
    for r in range(RESTARTS):
        name = "restart%d.csv" % r
        rows = guarded(name, lambda: _read_rows(outdir / name))
        if rows is None:
            continue
        files[name] = rows
        if locked is None:
            continue
        before = len(reasons)
        guarded(name, lambda: _check_restart(rows, r, *locked))
        if len(reasons) == before:
            metrics = restart_metrics(rows)
            reasons.extend("restart%d: %s" % (r, f) for f in metrics["failures"])
            restarts.append(dict(restart=r, **metrics))

    # exact output check of every parsed row against its own seed and rounds
    named = [(name, row) for name, rows in files.items() for row in rows if row["arm"] in CHECKED
             and row["gfx_rounds"] <= _M32 and row["ptx_rounds"] <= _M32 and row["seed"] <= _M32]
    if locked is not None:
        allowed = set(CONTROL_ROUNDS) | {CAL_START << i for i in range(CAL_DOUBLINGS + 1)}
        # corrupted round counts were already reported above; do not spend time on them
        named = [(n, r) for n, r in named if {r["gfx_rounds"], r["ptx_rounds"]} <= allowed]
        expected = expected_words([(r["arm"], r["seed"], r["gfx_rounds"], r["ptx_rounds"])
                                   for _, r in named])
        bad = [(n, r) for (n, r), words in zip(named, expected) if r["words"] != words]
        if bad:
            reasons.append("%d rows with wrong output words, first: %s block %d %s"
                           % (len(bad), bad[0][0], bad[0][1]["block"], bad[0][1]["arm"]))

    if reasons:
        verdict = "Inconclusive"
    else:
        passed = sum(m["passes"] for m in restarts)
        verdict = ("Candidate compression" if passed == RESTARTS
                   else "Criterion not met" if passed == 0 else "Mixed")
    return {"verdict": verdict, "reasons": reasons, "locked": locked, "restarts": restarts}


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("usage: python3 analyze.py OUTDIR")
    result = analyze(sys.argv[1])
    text = json.dumps(result, indent=1)
    (Path(sys.argv[1]) / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
