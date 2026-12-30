#!/usr/bin/env python3
"""E12 collection driver. From the built directory: python3 -B run.py OUTDIR

One ./host CELL process per restart and cell, on E07's base schedule: the same rows and
seeds for all four cells of a restart, cells in Williams order. No conditioning process,
no retry: the first failure stops the run. The base revision is the one recorded at
staging in ../base-revision.
"""
import importlib.util
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("domain_run", HERE.parent / "domain" / "run.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)
A, R = D.A, D.R  # frozen ../queue analyze and run

CELLS = ("A", "B", "C", "D")
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")  # by restart
MODE = "base"
REQUIRED = ("host", "base.ptx", "base.vert.spv", "base.frag.spv")
SOURCES = ("queue", "domain", "bridge")  # sibling directories the build and this driver read
REVISION = HERE.parent / "base-revision"


def process_order():
    """[(restart, position, cell)] in execution order."""
    return [(restart, position, cell)
            for restart, cells in enumerate(ORDER) for position, cell in enumerate(cells)]


def process_name(restart, cell):
    return "restart%d/%s" % (restart, cell)


class Host(D.Host):
    """One ./host CELL process."""

    def __init__(self, cell, csv_path):
        self.mode = MODE
        self.argv = [R.HOST, cell]
        self.csv = open(csv_path, "x")
        with open(csv_path.with_suffix(".stderr"), "x") as errors:  # the child keeps its own handle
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


def run_process(out, status, restart, position, cell):
    name = process_name(restart, cell)
    csv_path = out / (name + ".csv")
    csv_path.parent.mkdir(exist_ok=True)
    record = {"name": name, "cell": cell, "restart": restart, "position": position,
              "clocks_before": R.clocks()}
    status["processes"].append(record)
    record["launched_utc"] = D.utc()
    launched = time.monotonic()
    host = Host(cell, csv_path)
    record["argv"] = host.argv
    failed = True
    try:
        host.header()
        record["ready_s"] = time.monotonic() - launched
        for request in D.schedule(restart):
            host.trial(*request)
        failed = False
    finally:
        record["exit"] = host.close(failed)
        record["ended_utc"] = D.utc()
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
    """Built directory, the staged sibling sources and the base revision record."""
    found = R.hashes()
    paths = {}
    for directory in SOURCES:
        for pattern in R.HASHED[1:]:
            for path in (HERE.parent / directory).glob(pattern):
                paths["../%s/%s" % (directory, path.name)] = path
    if REVISION.is_file():
        paths["../base-revision"] = REVISION
    for name, path in sorted(paths.items()):
        found[name] = R.hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def base_revision():
    text = REVISION.read_text().strip() if REVISION.is_file() else ""
    if not re.fullmatch("[0-9a-f]{40}", text):
        raise R.Failure("no staged base revision; run from a job.sh stage copy")
    return text


def execute(out, status):
    before = hashes()
    missing = [name for name in REQUIRED if name not in before]
    if missing:
        raise R.Failure("run from the built directory; missing %s" % ", ".join(missing))
    order = process_order()
    R.write_json(out / "provenance.json", {
        "experiment": "e12",
        "revision": base_revision(),
        "sha256": before,
        "platform": platform.platform(), "python": platform.python_version(),
        "gxx": R.command(["g++", "--version"]),
        "protocol": {"master_seed": A.MASTER_SEED, "mode": MODE, "restarts": D.RESTARTS,
                     "blocks": D.BLOCKS, "warmup_blocks": D.WARMUP_BLOCKS,
                     "rounds": D.ROUNDS[MODE], "cells": CELLS,
                     "order": [process_name(restart, cell) for restart, _, cell in order]},
    })
    for process in order:
        if hashes() != before:
            raise R.Failure("binaries or sources changed during the run")
        run_process(out, status, *process)
    if hashes() != before:
        raise R.Failure("binaries or sources changed during the run")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit("run: %s is not empty; refusing to overwrite collected data" % out)
    os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
    status = {"experiment": "e12", "complete": False, "error": None, "processes": []}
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
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -B run.py OUTDIR")
    run(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
