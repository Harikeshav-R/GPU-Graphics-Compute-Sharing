#!/usr/bin/env python3
"""E12 analysis. Usage: python3 -B analyze.py OUTDIR   (writes OUTDIR/summary.json)

Preregistered in ../SPLIT.md. Global validity (schedule, files and hashes, logged gates, exact
outputs, row timing): any failure makes the study Inconclusive and no timing is reported.
Otherwise each cell is labelled per restart as in E07/E11 and the solo medians are compared.
Row checks, gates, labels and the CPU replay are the frozen ../domain analyzer's, the
per-restart gates and the negative control the frozen ../bridge analyzer's.
"""
import hashlib
import importlib.util
import json
import os
import posixpath
import re
import sys
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True

RESEARCH = Path(__file__).resolve().parent.parent


def _bridge_analyzer():
    """The frozen ../bridge/analyze.py under another name; this file reuses its own."""
    path = Path(__file__).resolve().parent.parent / "bridge" / "analyze.py"
    spec = importlib.util.spec_from_file_location("bridge_analyze", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B = _bridge_analyzer()
D, E = B.D, B.E  # frozen ../domain run and analyze

# cell: (devices, gfx_owner, ptx_owner, idle_gl)
CELLS = {"A": (1, 0, 0, 0), "B": (2, 0, 1, 0), "C": (1, 0, 0, 1), "D": (2, 0, 0, 0)}
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")  # one row per restart
PAIRS = ("BA", "CA", "DA", "BD")  # solo medians compared per restart, numerator first
BASE_REVISION = "325188b603df1dbbfadfbe87f49fd6fa4f3ff5d6"
# provenance keys are relative to research/split
BUILT = ("host", "base.ptx", "base.vert.spv", "base.frag.spv")
SOURCES = tuple("host.cpp build.sh job.sh run.py "
                "../bridge/gl.cpp ../bridge/gl.hpp "
                "../queue/analyze.py ../queue/run.py ../queue/kernel.cu "
                "../domain/run.py ../domain/graphics.cpp ../domain/ptx.cpp ../domain/common.hpp "
                "../domain/native.hpp ../domain/oracle.hpp "
                "../domain/base.vert.spv ../domain/base.frag.spv".split())
SAME_AS_SOURCE = {name: "../domain/" + name for name in ("base.vert.spv", "base.frag.spv")}

RETAINED = "Retained across split"
LOSS = "Split-associated loss"
NOT_ISOLATED = "Loss not isolated from device setup"
UNRESOLVED = "Unresolved"
INCONCLUSIVE = E.INCONCLUSIVE

SCOPE = ("Elapsed-time comparison of one Vulkan graphics chain and one embedded compute-only PTX "
         "chain on one logical device or on two, one process, one GPU and driver. No result "
         "shows a mechanism, native OpenGL overlap, instruction issue, SM occupancy, spatial "
         "partitioning or exclusion.")
COUNTERHYPOTHESES = (
    "Device creation order or index: PTX in B runs on the second logical device; D creates one "
    "but never submits on it.",
    "Per-device driver context or channel setup, not the split of the two queues, may set B.",
    "Clock or power state and the overhead of an idle device or GL context are sampled only "
    "before and after each process.",
    "Four restarts in one job are not independent sessions; C and Q thresholds are not "
    "confidence bounds.",
)


def research_path(key):
    """A provenance key as a path relative to research/."""
    return posixpath.normpath("split/" + key)


# --- collection checks -----------------------------------------------------------------

def check_hashes(provenance, job, research):
    """Recorded hashes against the build record, the staging manifest, local sources and
    the staged base revision."""
    hashes = provenance["sha256"]
    missing = [name for name in BUILT + SOURCES + ("../base-revision",) if name not in hashes]
    if missing:
        raise ValueError("hash missing: %s" % ", ".join(missing))
    manifest = job / "manifest.sha256"
    records = B.read_record(manifest if manifest.exists() else job.parent / "manifest.sha256")
    records.update(B.read_record(job / "build.sha256", "split/"))
    for name, digest in hashes.items():
        path = research_path(name)
        if (path in records or name in BUILT + SOURCES) and records.get(path) != digest:
            raise ValueError("%s differs from the build record or manifest" % path)
    for name in SOURCES:
        path = research_path(name)
        if hashlib.sha256((research / path).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError("%s differs from the local source" % path)
    for built, source in SAME_AS_SOURCE.items():
        if hashes[built] != hashes[source]:
            raise ValueError("%s differs from the E07 SPIR-V" % built)
    if hashlib.sha256((research / B.E07_PTX).read_bytes()).hexdigest() != hashes["base.ptx"]:
        raise ValueError("base.ptx differs from the E07 PTX")
    staged = job / "base-revision"
    data = (staged if staged.exists() else job.parent / "base-revision").read_bytes()
    revision = provenance["revision"]
    if hashlib.sha256(data).hexdigest() != hashes["../base-revision"]:
        raise ValueError("base-revision differs from the recorded hash")
    if revision != BASE_REVISION or data.decode().strip() != revision:
        raise ValueError("revision is not the preregistered base %s" % BASE_REVISION)


def process_order():
    """[(restart, position, cell)] in execution order."""
    return [(restart, position, cell) for restart, cells in enumerate(ORDER)
            for position, cell in enumerate(cells)]


def process_name(restart, cell):
    return "restart%d/%s" % (restart, cell)


def check_log(log, cell):
    """E07 host gates on the compute-only route, the cell marker, the two-device gates of
    B and D and the GL device match of C, each exactly where it belongs."""
    E.check_log(log, "base", "compute")
    devices, gfx_owner, ptx_owner, idle_gl = CELLS[cell]
    marker = ("split: cell=%s devices=%d gfx_owner=%d ptx_owner=%d idle_gl=%d"
              % (cell, devices, gfx_owner, ptx_owner, idle_gl))
    if [line for line in log if line.startswith("split: cell=")] != [marker]:
        raise ValueError("log lacks the cell marker %r" % marker)
    two = [line for line in log if "distinct_devices" in line or "identical_config" in line]
    if two != (["split: distinct_devices=1 identical_config=1"] if devices == 2 else []):
        raise ValueError("two-device gates do not fit cell %s" % cell)
    egl = [line for line in log if "egl_uuid_match" in line]
    if egl != (["bridge: egl_uuid_match=1 gl_uuid_match=1"] if idle_gl else []):
        raise ValueError("GL device match lines do not fit cell %s" % cell)


def configuration(record, log, idle_gl):
    """What must be equal across processes: GPU name and driver of both endpoint snapshots,
    the host's device, extension, feature, queue and backend lines, and for the cells with a
    GL context its vendor, renderer and version."""
    found = {}
    for end in ("clocks_before", "clocks_after"):
        values = record[end]["output"].splitlines()[-1].split(",")
        found[end] = tuple(v.strip() for v in values[1:3])
    return {"GPU name or driver": set(found.values()),
            "host configuration": [line for line in log if line.startswith("host: ")
                                   and not line.startswith("host: wrong_seed_")],
            "GL implementation": [line for line in log if line.startswith("bridge: gl_vendor=")]
            if idle_gl else None}


def check_common(configurations):
    """One GPU name and driver and equal applicable configurations in all processes."""
    for key in ("GPU name or driver", "host configuration", "GL implementation"):
        seen = []
        for name, found in configurations:
            value = found[key]
            if value is None:
                continue
            if seen and value != seen[0][1]:
                raise ValueError("%s differs between %s and %s" % (key, seen[0][0], name))
            if key == "GPU name or driver" and len(value) != 1:
                raise ValueError("%s changes within %s" % (key, name))
            seen.append((name, value))


def load_collection(outdir, research, reasons, anomalies):
    """{(restart, "split", cell): rows}; appends every global failure to reasons."""

    def guarded(name, fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
            reasons.append("%s: %s" % (name, err))
            return None

    def load(name):
        document = json.loads((outdir / name).read_text())
        if document["experiment"] != "e12":
            raise ValueError("not an E12 record")
        return document

    provenance = guarded("provenance.json", lambda: load("provenance.json"))
    status = guarded("status.json", lambda: load("status.json"))
    order = process_order()
    names = [process_name(restart, cell) for restart, _, cell in order]
    records = {}

    def check_protocol():
        want = {"master_seed": D.A.MASTER_SEED, "mode": "base", "restarts": D.RESTARTS,
                "blocks": D.BLOCKS, "warmup_blocks": D.WARMUP_BLOCKS,
                "rounds": D.ROUNDS["base"], "cells": list(CELLS), "order": names}
        if provenance["protocol"] != want:
            raise ValueError("recorded protocol differs from the preregistered protocol")

    def check_status():
        records.update((p["name"], p) for p in status["processes"])
        if status["complete"] is not True or status["error"] is not None:
            raise ValueError("run incomplete: %s" % status["error"])
        if [p["name"] for p in status["processes"]] != names:
            raise ValueError("processes missing or out of order")

    guarded("provenance.json", check_protocol)
    guarded("hashes", lambda: check_hashes(provenance, outdir.resolve().parent, research))
    guarded("status.json", check_status)
    configurations = []

    def check_process(name, restart, position, cell):
        record = records[name]
        if tuple(record[k] for k in ("cell", "restart", "position")) != (cell, restart, position):
            raise ValueError("process record does not match the preregistered order")
        if record["exit"] != 0:
            raise ValueError("host exit status %s" % record["exit"])
        if record["argv"] != ["./host", cell]:
            raise ValueError("wrong host command")
        for end in ("clocks_before", "clocks_after"):
            E.check_clock_snapshot(record[end])
        for suffix in ("csv", "stderr"):
            data = (outdir / (name + "." + suffix)).read_bytes()
            if hashlib.sha256(data).hexdigest() != record[suffix + "_sha256"]:
                raise ValueError("%s changed since it was collected" % suffix)
        log = (outdir / (name + ".stderr")).read_text().splitlines()
        check_log(log, cell)
        configurations.append((name, configuration(record, log, CELLS[cell][3])))
        other = sum(not line.startswith(("host: ", "split: ", "bridge: ")) for line in log)
        if other:
            anomalies.append("%s: %d stderr lines not from the host" % (name, other))

    def read_rows(name, restart):
        rows = D.A._read_rows(outdir / (name + ".csv"))
        wanted = D.schedule(restart)
        if len(rows) != len(wanted) or records[name]["rows"] != len(wanted):
            raise ValueError("%d rows, expected %d" % (len(rows), len(wanted)))
        for row, request in zip(rows, wanted):
            D.check_row(row, "base", *request)
            if max(row["words"]) > E.M32:
                raise ValueError("word outside uint32 in block %d %s" % request[:2])
            if row["skew_ns"] > row["elapsed_ns"]:
                raise ValueError("skew exceeds elapsed_ns in block %d %s" % request[:2])
            row["mode"] = "base"
        return rows

    rows_of = {}
    for name, (restart, position, cell) in zip(names, order):
        guarded(name, lambda: check_process(name, restart, position, cell))
        rows = guarded(name, lambda: read_rows(name, restart))
        if rows is not None:
            rows_of[restart, "split", cell] = rows
    guarded("configuration", lambda: check_common(configurations))
    return rows_of


# --- timing and decision ---------------------------------------------------------------

def restart_timing(rows, restart):
    """E11 per-restart medians, C, Q and skew and balance gates, plus each arm's range."""
    timing = B.restart_timing(rows, restart)
    measured = [r for r in rows if r["block"] >= D.WARMUP_BLOCKS]
    timing["range_ns"] = {}
    for arm in D.A.ARMS:
        elapsed = [r["elapsed_ns"] for r in measured if r["arm"] == arm]
        timing["range_ns"][arm] = [min(elapsed), max(elapsed)]
    return timing


def across_restarts(restarts):
    """{arm: {min, median, max}} of the per-restart medians."""
    spread = {}
    for arm in D.A.ARMS:
        values = [t["medians_ns"][arm] for t in restarts]
        spread[arm] = {"min": min(values), "median": median(values), "max": max(values)}
    return spread


def comparability(cells):
    """Per restart: every PAIRS solo median pair within a factor 1.10; ratios of all arms."""
    restarts = []
    for r in range(D.RESTARTS):
        entry = {"restart": r, "within": {}, "ratios": {}}
        for pair in PAIRS:
            one, other = (cells[name]["restarts"][r] for name in pair)
            key = "%s/%s" % tuple(pair)
            entry["within"][key] = E.solos_within(one, other, 11, 10)
            entry["ratios"][key] = {arm: one["medians_ns"][arm] / other["medians_ns"][arm]
                                    for arm in D.A.ARMS}
        restarts.append(entry)
    comparable = all(ok for x in restarts for ok in x["within"].values())
    return {"comparable": comparable, "restarts": restarts}


def decide(cells, comparable):
    """(verdict, why), by the precedence of ../SPLIT.md. C never changes the verdict except
    through its own validity and the C/A comparability."""
    labels = {name: cell["verdict"] for name, cell in cells.items()}
    why = ["cell %s: %s" % item for item in labels.items() if item[1] == INCONCLUSIVE]
    if why:
        return INCONCLUSIVE, why
    if not comparable:
        return INCONCLUSIVE, ["solo durations are not comparable"]
    if labels["A"] != E.COMPRESSION:
        return INCONCLUSIVE, ["positive control: cell A is %s" % labels["A"]]
    why = ["active split B: %s; idle second device D: %s" % (labels["B"], labels["D"])]
    if labels["B"] == E.COMPRESSION:
        return RETAINED, why
    if labels["B"] == E.NOT_MET and labels["D"] == E.COMPRESSION:
        return LOSS, why
    if labels["B"] == E.NOT_MET and labels["D"] == E.NOT_MET:
        return NOT_ISOLATED, why
    return UNRESOLVED, why


def analyze(outdir, research=RESEARCH):
    outdir = Path(outdir)
    reasons, anomalies = [], []
    rows_of = load_collection(outdir, Path(research), reasons, anomalies)
    reasons.extend(E.check_outputs(rows_of))
    reasons.extend(B.check_negative_controls(rows_of))
    if reasons:
        return {"experiment": "e12", "verdict": INCONCLUSIVE, "reasons": reasons,
                "anomalies": anomalies}
    cells = {}
    for name, (devices, gfx_owner, ptx_owner, idle_gl) in CELLS.items():
        restarts = [restart_timing(rows_of[r, "split", name], r) for r in range(D.RESTARTS)]
        cells[name] = dict(devices=devices, gfx_owner=gfx_owner, ptx_owner=ptx_owner,
                           idle_gl=idle_gl, across_restarts_ns=across_restarts(restarts),
                           **E.condition_timing(restarts))
        anomalies.extend("cell %s restart%d: skew or solo-balance gate not met"
                         % (name, t["restart"]) for t in restarts if not t["timing_valid"])
    compared = comparability(cells)
    verdict, why = decide(cells, compared["comparable"])
    return {"experiment": "e12", "verdict": verdict, "why": why, "reasons": [],
            "conditions": cells, "comparability": compared,
            "idle_gl_cell_C": cells["C"]["verdict"],
            "exclusions": "blocks 0-%d of every process (warm-up); no other row or process"
                          % (D.WARMUP_BLOCKS - 1),
            "anomalies": anomalies, "counterhypotheses": COUNTERHYPOTHESES, "scope": SCOPE}


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("usage: python3 -B analyze.py OUTDIR")
    result = analyze(sys.argv[1])
    text = json.dumps(result, indent=1)
    (Path(sys.argv[1]) / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
