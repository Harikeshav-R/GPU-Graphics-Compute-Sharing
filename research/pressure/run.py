#!/usr/bin/env python3
"""E09 collection driver. From research/pressure/ after the build: python3 -B run.py OUTDIR e09|e09b

One pilot process, then restarts 0-3, each a fresh ./host. Every process starts with 24
conditioning rows (gfx, ptx alternating; width 256, 256 blocks, 65536 rounds, deferred,
shared 0; block labels 100-123). The pilot then runs 7 solo rows (block labels 200-206)
per active width (at 256 blocks) and per PTX block count (at width 256), deferred, shared 0,
and locks rounds = INIT * 3 ms / median(last 5 elapsed_ns), rounded half up and clamped to
[4096, 1048576]. No retune: all restarts use lock.json.

Restart r, block b in 0-7 (0-1 warm-up): key = E04 _key(r, b). The study's cells, in the
order listed by cells(), are Fisher-Yates shuffled (i from n-1 down to 1, j = next() mod
(i+1)) with SplitMix64(out(key + 7)); then, in shuffled cell order and continuing that
stream, the unshuffled E04 arm list is shuffled for each cell. An arm's seed is the E04
seed of (r, b, arm), shared by all cells. The E08 reference cells of e09 (width 256,
16 and 256 blocks, inline, 65536 rounds both sides, uncalibrated) are shuffled among the
others and labelled block b + 8.

Rows are checked for shape only; analysis is separate. One attempt: the first failure ends
the run. CUDA_VISIBLE_DEVICES must be exactly the assigned GPU's full UUID;
CUDA_LAUNCH_BLOCKING is removed from the hosts' environment.
"""
import hashlib
import importlib.util
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("domain_run", HERE.parent / "domain" / "run.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)
A, R = D.A, D.R  # frozen ../queue analyze and run

HEADER = ("block,arm,seed,width,blocks,gfx_rounds,ptx_rounds,path,shared,"
          "elapsed_ns,skew_ns,ready_ns,gfx_checked,ptx_checked,words")
FIELDS = HEADER.split(",")
REQUEST = FIELDS[:9]
RESTARTS = 4
BLOCKS = 8
WARMUP_BLOCKS = 2
CONDITIONING_ROWS = 24
CONDITIONING_LABEL = 100
CONDITIONING_ROUNDS = 65536
CALIBRATION_ROWS = 7
CALIBRATION_DISCARD = 2
CALIBRATION_LABEL = 200
REFERENCE_LABEL = 8  # added to the block of a reference row
REFERENCE_ROUNDS = 65536
TARGET_NS = 3000000
ROUND_LIMITS = (4096, 1048576)
THREADS = 256
WORDS = 256  # emitted per active side
INITIAL_GFX = {64: 262144, 256: 65536}  # width -> pilot rounds
INITIAL_PTX = {1: 262144, 16: 262144, 256: 131072, 1024: 32768}  # blocks -> pilot rounds
STUDIES = {
    "e09": {"widths": (64, 256), "blocks": (1, 16, 256),
            "paths": ("inline", "transition", "deferred"), "shared": (0,), "references": (16, 256)},
    "e09b": {"widths": (64, 256), "blocks": (1024,),
             "paths": ("deferred",), "shared": (0, 49152), "references": ()},
}
REQUIRED = ("host", "wide.ptx", "../domain/wide.frag.spv", "../domain/base.vert.spv")
DOMAIN_FILES = ("wide.cu", "wide.frag.spv", "base.vert.spv")


def cells(study):
    """[(width, blocks, path, shared, reference)] in unshuffled order."""
    s = STUDIES[study]
    return [(w, b, p, m, False) for w in s["widths"] for b in s["blocks"]
            for p in s["paths"] for m in s["shared"]] + [
        (256, b, "inline", 0, True) for b in s["references"]]


def _shuffled(items, rng):
    items = list(items)
    for i in range(len(items) - 1, 0, -1):
        j = rng.next() % (i + 1)
        items[i], items[j] = items[j], items[i]
    return items


def conditioning(process):
    """Requests opening process 0-3 (restarts) or 4 (pilot)."""
    seeds = A.SplitMix64(A._key(process, CONDITIONING_LABEL))
    return [(CONDITIONING_LABEL + i, ("gfx", "ptx")[i % 2], seeds.next() & 0xffffffff, 256, 256,
             CONDITIONING_ROUNDS, CONDITIONING_ROUNDS, "deferred", 0)
            for i in range(CONDITIONING_ROWS)]


def schedule(study, restart, locked):
    """Measured requests of one restart; locked = {"gfx": {width: rounds}, "ptx": {blocks: rounds}}."""
    requests = []
    for block in range(BLOCKS):
        seeds = dict(A.block_schedule(restart, block))
        rng = A.SplitMix64(A._out(A._key(restart, block) + 7))
        for width, blocks, path, shared, reference in _shuffled(cells(study), rng):
            if reference:
                label, rounds = block + REFERENCE_LABEL, (REFERENCE_ROUNDS, REFERENCE_ROUNDS)
            else:
                label, rounds = block, (locked["gfx"][width], locked["ptx"][blocks])
            requests += [(label, arm, seeds[arm], width, blocks) + rounds + (path, shared)
                         for arm in _shuffled(A.ARMS, rng)]
    return requests


def calibration(study):
    """[(side, level, [request])] of the pilot, in execution order."""
    s = STUDIES[study]
    seeds = A.SplitMix64(A._key(RESTARTS, CALIBRATION_LABEL))
    levels = [("gfx", w, w, 256, INITIAL_GFX[w], INITIAL_PTX[256]) for w in s["widths"]]
    levels += [("ptx", b, 256, b, INITIAL_GFX[256], INITIAL_PTX[b]) for b in s["blocks"]]
    return [(side, level, [(CALIBRATION_LABEL + i, side, seeds.next() & 0xffffffff, width, blocks,
                            gfx_rounds, ptx_rounds, "deferred", 0)
                           for i in range(CALIBRATION_ROWS)])
            for side, level, width, blocks, gfx_rounds, ptx_rounds in levels]


def lock_rounds(initial, elapsed):
    """Rounds reaching TARGET_NS, from all calibration elapsed_ns of one level."""
    mid = int(median(elapsed[CALIBRATION_DISCARD:]))
    low, high = ROUND_LIMITS
    return min(high, max(low, (initial * TARGET_NS + mid // 2) // mid))


def parse_row(line):
    f = line.split(",")
    if len(f) != len(FIELDS):
        raise ValueError("expected %d fields: %r" % (len(FIELDS), line))
    row = dict(zip(FIELDS, f))
    for name in row:
        if name == "words":
            row[name] = [A._uint(w) for w in row[name].split(":")]
        elif name not in ("arm", "path"):
            row[name] = A._uint(row[name])
    return row


def check_row(row, request):
    """Raise ValueError unless row answers request with the expected shape."""
    got = tuple(row[n] for n in REQUEST)
    if got != request:
        raise ValueError("row %r does not match request %r" % (got, request))
    where = "in block %d %s" % (row["block"], row["arm"])
    gfx, ptx = (lanes > 0 for lanes in A.CHECKED[row["arm"]])
    checked = (row["width"] ** 2 * gfx, row["blocks"] * THREADS * ptx)
    if (row["gfx_checked"], row["ptx_checked"]) != checked:
        raise ValueError("unverified outputs " + where)
    if len(row["words"]) != WORDS * (gfx + ptx):
        raise ValueError("wrong word count " + where)
    elapsed, ready = row["elapsed_ns"], row["ready_ns"]
    if elapsed <= 0:
        raise ValueError("non-positive elapsed_ns " + where)
    if ready < elapsed or ((not gfx or row["path"] == "inline") and ready != elapsed):
        raise ValueError("inconsistent ready_ns " + where)
    if row["skew_ns"] > elapsed or (row["skew_ns"] and not row["arm"].startswith("dual")):
        raise ValueError("invalid skew_ns " + where)


class Host(D.Host):
    """One ./host process."""

    def __init__(self, csv_path):
        self.argv = [R.HOST]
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

    def header(self):
        if self._line() != HEADER:
            raise R.Failure("unexpected CSV header")

    def trial(self, request):
        try:
            self.proc.stdin.write("%d %s %d %d %d %d %d %s %d\n" % request)
            self.proc.stdin.flush()
        except OSError:
            raise R.Failure("host stopped accepting input")
        row = parse_row(self._line())
        self.rows += 1
        check_row(row, request)
        return row


def run_process(out, status, name, body):
    """Run body(host) in a fresh ./host and return its result."""
    csv_path = out / (name + ".csv")
    record = {"name": name, "clocks_before": R.clocks()}
    status["processes"].append(record)
    record["launched_utc"] = D.utc()
    launched = time.monotonic()
    host = Host(csv_path)
    record["argv"] = host.argv
    failed = True
    try:
        host.header()
        record["ready_s"] = time.monotonic() - launched
        result = body(host)
        failed = False
    finally:
        record["exit"] = host.close(failed)
        record["ended_utc"] = D.utc()
        record["rows"] = host.rows
        for suffix in ("csv", "stderr"):
            record[suffix + "_sha256"] = hashlib.sha256(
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
    return result


def hashes():
    """Built directory plus the frozen ../queue and ../domain files used."""
    found = D.hashes()
    for name in DOMAIN_FILES:
        path = Path("..") / "domain" / name
        if path.is_file():
            found["../domain/" + name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def pilot(host, study):
    for request in conditioning(RESTARTS):
        host.trial(request)
    locked = {"gfx": {}, "ptx": {}}
    for side, level, requests in calibration(study):
        elapsed = [host.trial(request)["elapsed_ns"] for request in requests]
        initial = (INITIAL_GFX if side == "gfx" else INITIAL_PTX)[level]
        locked[side][level] = lock_rounds(initial, elapsed)
    return locked


def restart(host, study, index, locked):
    for request in conditioning(index) + schedule(study, index, locked):
        host.trial(request)


def execute(out, status):
    before = hashes()
    missing = [name for name in REQUIRED if name not in before]
    if missing:
        raise R.Failure("run from the built directory; missing %s" % ", ".join(missing))
    study = status["study"]
    R.write_json(out / "provenance.json", {
        "study": study,
        "sha256": before,
        "platform": platform.platform(), "python": platform.python_version(),
        "revision": R.command(["git", "rev-parse", "HEAD"]),
        "local_changes": R.command(["git", "status", "--porcelain", "--", "."]),
        "gxx": R.command(["g++", "--version"]),
        "protocol": {"master_seed": A.MASTER_SEED, "restarts": RESTARTS, "blocks": BLOCKS,
                     "warmup_blocks": WARMUP_BLOCKS, "conditioning_rows": CONDITIONING_ROWS,
                     "calibration_rows": CALIBRATION_ROWS,
                     "calibration_discard": CALIBRATION_DISCARD, "target_ns": TARGET_NS,
                     "round_limits": ROUND_LIMITS, "cells": cells(study)},
    })

    def unchanged():
        if hashes() != before:
            raise R.Failure("binaries or sources changed during the run")

    unchanged()
    locked = run_process(out, status, "pilot", lambda host: pilot(host, study))
    R.write_json(out / "lock.json", {"gfx_rounds": locked["gfx"], "ptx_rounds": locked["ptx"],
                                     "sha256": before})
    for index in range(RESTARTS):
        unchanged()
        run_process(out, status, "restart%d" % index,
                    lambda host: restart(host, study, index, locked))
    unchanged()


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
        sys.exit("usage: python3 -B run.py OUTDIR e09|e09b")
    run(Path(sys.argv[1]), sys.argv[2])


if __name__ == "__main__":
    main()
