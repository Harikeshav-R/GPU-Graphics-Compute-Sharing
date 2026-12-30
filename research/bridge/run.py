#!/usr/bin/env python3
"""E11 collection driver. From the built directory: python3 -B run.py OUTDIR

One ./host base ROUTE GFX process per restart and cell, on E07's base schedule: the same
rows and seeds for all four cells of a restart, cells in Williams order. No conditioning
process, no retry: the first failure stops the run.
"""
import importlib.util
import os
import platform
import queue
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

CELLS = {"A": ("vk", "compute"), "B": ("vk", "native"),
         "C": ("gl", "compute"), "D": ("gl", "native")}
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")  # by restart
REQUIRED = ("host", "base.ptx", "base.vert.spv", "base.frag.spv")
SOURCES = ("queue", "domain")  # frozen sibling directories the build and this driver read


def process_order():
    """[(restart, position, cell)] in execution order."""
    return [(restart, position, cell)
            for restart, cells in enumerate(ORDER) for position, cell in enumerate(cells)]


def process_name(restart, cell):
    return "restart%d/%s-%s" % ((restart,) + CELLS[cell])


class Host(D.Host):
    """One ./host base ROUTE GFX process."""

    def __init__(self, gfx, route, csv_path):
        self.mode = "base"
        self.argv = [R.HOST, self.mode, route, gfx]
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
    gfx, route = CELLS[cell]
    name = process_name(restart, cell)
    csv_path = out / (name + ".csv")
    csv_path.parent.mkdir(exist_ok=True)
    record = {"name": name, "cell": cell, "gfx": gfx, "route": route, "restart": restart,
              "position": position, "clocks_before": R.clocks()}
    status["processes"].append(record)
    record["launched_utc"] = D.utc()
    launched = time.monotonic()
    host = Host(gfx, route, csv_path)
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
    """Built directory plus the frozen sources it was built from or executes."""
    found = R.hashes()
    for path in sorted(HERE.glob("*.patch")):
        found[path.name] = R.hashlib.sha256(path.read_bytes()).hexdigest()
    for directory in SOURCES:
        for pattern in R.HASHED[1:]:
            for path in sorted((HERE.parent / directory).glob(pattern)):
                found["../%s/%s" % (directory, path.name)] = R.hashlib.sha256(
                    path.read_bytes()).hexdigest()
    return found


def execute(out, status):
    before = hashes()
    missing = [name for name in REQUIRED if name not in before]
    if missing:
        raise R.Failure("run from the built directory; missing %s" % ", ".join(missing))
    order = process_order()
    R.write_json(out / "provenance.json", {
        "experiment": "e11",
        "sha256": before,
        "platform": platform.platform(), "python": platform.python_version(),
        "revision": R.command(["git", "rev-parse", "HEAD"]),
        "local_changes": R.command(["git", "status", "--porcelain", "--", "."]),
        "gxx": R.command(["g++", "--version"]),
        "protocol": {"master_seed": A.MASTER_SEED, "mode": "base", "restarts": D.RESTARTS,
                     "blocks": D.BLOCKS, "warmup_blocks": D.WARMUP_BLOCKS,
                     "rounds": D.ROUNDS["base"], "cells": CELLS,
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
    status = {"experiment": "e11", "complete": False, "error": None, "processes": []}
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
