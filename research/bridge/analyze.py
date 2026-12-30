#!/usr/bin/env python3
"""E11 analysis. Usage: python3 analyze.py OUTDIR   (writes OUTDIR/summary.json)

OUTDIR is the job's out/ directory, with build.sha256 beside it and manifest.sha256 beside it
or one level higher (the staged layout). Rules are preregistered in ../BRIDGE.md. Global validity (complete schedule in order, files and hashes
against the build record and local sources, logged gates, row shape, seeds, exact outputs and
oracle negative controls): any failure makes the verdict Inconclusive and nothing else is
reported. Cells are analysed per restart, never pooled, excluding only the warm-up blocks.
"""
import hashlib
import importlib.util
import json
import os
import posixpath
import sys
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent


def _domain_modules():
    """Load the frozen ../domain analyzer and its driver; this directory reuses their names."""
    loaded = []
    shadowed = sys.modules.get("run")
    for alias, name in (("run", "run"), ("domain_analyze", "analyze")):
        spec = importlib.util.spec_from_file_location("e11_domain_" + name,
                                                      RESEARCH / "domain" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if alias == "run":
            sys.modules["run"] = module  # domain/analyze.py does `import run as D`
        loaded.append(module)
    if shadowed is None:
        del sys.modules["run"]
    else:
        sys.modules["run"] = shadowed
    return loaded


D, E = _domain_modules()

CELLS = {"A": ("vk", "compute"), "B": ("vk", "native"),
         "C": ("gl", "compute"), "D": ("gl", "native")}
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")  # one row per restart
WRONG_SEED_XOR = 0x40000000
E07_PTX = "domain/data/e07-attempt1/base.ptx"
# provenance keys are relative to research/bridge
BUILT = ("host", "host.gen.cpp", "base.ptx", "base.vert.spv", "base.frag.spv")
SOURCES = tuple("host.patch gl.cpp gl.hpp build.sh job.sh run.py "
                "../queue/analyze.py ../queue/run.py ../queue/kernel.cu "
                "../domain/run.py ../domain/host.cpp ../domain/graphics.cpp ../domain/ptx.cpp "
                "../domain/common.hpp ../domain/native.hpp ../domain/oracle.hpp "
                "../domain/base.vert.spv ../domain/base.frag.spv".split())
SAME_AS_SOURCE = {name: "../domain/" + name for name in ("base.vert.spv", "base.frag.spv")}

TRANSFERS = "Contrast transfers"
NO_TRANSFER = "No transfer under test"
FOLLOW_UP = "Native GL candidate: follow-up required"
UNRESOLVED = "Unresolved"
INCONCLUSIVE = E.INCONCLUSIVE

SCOPE = ("Elapsed-time contrast of two PTX routes beside two independent graphics clients in one "
         "process, on one GPU and driver. Cross-client stress test, not driver causality. No "
         "result shows instruction overlap, SM occupancy, spatial partitioning or exclusion.")


def research_path(key):
    """A provenance key as a path relative to research/."""
    return posixpath.normpath("bridge/" + key)


# --- collection checks -----------------------------------------------------------------

def read_record(path, prefix=""):
    """{path relative to research/: hex} of a sha256sum file."""
    found = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(None, 1)
        found[posixpath.normpath(prefix + name.lstrip("*"))] = digest
    return found


def check_hashes(hashes, job, research):
    """Recorded hashes against the build record, the staging manifest and local sources."""
    missing = [name for name in BUILT + SOURCES if name not in hashes]
    if missing:
        raise ValueError("hash missing: %s" % ", ".join(missing))
    manifest = job / "manifest.sha256"
    records = read_record(manifest if manifest.exists() else job.parent / "manifest.sha256")
    records.update(read_record(job / "build.sha256", "bridge/"))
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
    if hashlib.sha256((research / E07_PTX).read_bytes()).hexdigest() != hashes["base.ptx"]:
        raise ValueError("base.ptx differs from the E07 PTX")


def process_order():
    """[(restart, position, cell)] in execution order."""
    return [(restart, position, cell) for restart, cells in enumerate(ORDER)
            for position, cell in enumerate(cells)]


def check_log(log, gfx, route):
    """E07 host gates, the E11 cell marker and, for GL only, the GL device match."""
    E.check_log(log, "base", route)
    if [line for line in log if line.startswith("bridge: gfx=")] != [
            "bridge: gfx=%s route=%s" % (gfx, route)]:
        raise ValueError("log lacks the cell marker gfx=%s route=%s" % (gfx, route))
    egl = [line for line in log if "egl_uuid_match" in line]
    if egl != (["bridge: egl_uuid_match=1 gl_uuid_match=1"] if gfx == "gl" else []):
        raise ValueError("GL device match lines do not fit gfx=%s" % gfx)


def load_collection(outdir, research, reasons, anomalies):
    """{(restart, gfx, route): rows}; appends every global failure to reasons."""

    def guarded(name, fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
            reasons.append("%s: %s" % (name, err))
            return None

    def load(name):
        document = json.loads((outdir / name).read_text())
        if document["experiment"] != "e11":
            raise ValueError("not an E11 record")
        return document

    provenance = guarded("provenance.json", lambda: load("provenance.json"))
    status = guarded("status.json", lambda: load("status.json"))
    order = process_order()
    names = [D.process_name(restart, *CELLS[cell]) for restart, _, cell in order]
    records = {}

    def check_protocol():
        want = {"master_seed": D.A.MASTER_SEED, "mode": "base", "restarts": D.RESTARTS,
                "blocks": D.BLOCKS, "warmup_blocks": D.WARMUP_BLOCKS,
                "rounds": D.ROUNDS["base"],
                "cells": {c: list(v) for c, v in CELLS.items()}, "order": names}
        if provenance["protocol"] != want:
            raise ValueError("recorded protocol differs from the preregistered protocol")

    def check_status():
        records.update((p["name"], p) for p in status["processes"])
        if status["complete"] is not True or status["error"] is not None:
            raise ValueError("run incomplete: %s" % status["error"])
        if [p["name"] for p in status["processes"]] != names:
            raise ValueError("processes missing or out of order")

    guarded("provenance.json", check_protocol)
    guarded("hashes", lambda: check_hashes(provenance["sha256"], outdir.resolve().parent,
                                           research))
    guarded("status.json", check_status)

    def check_process(name, restart, position, cell):
        record = records[name]
        gfx, route = CELLS[cell]
        if tuple(record[k] for k in ("cell", "gfx", "route", "restart", "position")) != (
                cell, gfx, route, restart, position):
            raise ValueError("process record does not match the preregistered order")
        if record["exit"] != 0:
            raise ValueError("host exit status %s" % record["exit"])
        if record["argv"] != ["./host", "base", route, gfx]:
            raise ValueError("wrong host command")
        for end in ("clocks_before", "clocks_after"):
            E.check_clock_snapshot(record[end])
        for suffix in ("csv", "stderr"):
            data = (outdir / (name + "." + suffix)).read_bytes()
            if hashlib.sha256(data).hexdigest() != record[suffix + "_sha256"]:
                raise ValueError("%s changed since it was collected" % suffix)
        log = (outdir / (name + ".stderr")).read_text().splitlines()
        check_log(log, gfx, route)
        other = sum(not line.startswith(("host: ", "bridge: ")) for line in log)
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
            rows_of[(restart,) + CELLS[cell]] = rows
    return rows_of


def check_negative_controls(rows_of):
    """The replay must reject every side of every process's first rows under a wrong seed."""
    requests = []
    for rows in rows_of.values():
        for side in E.SIDES:
            row = next(r for r in rows if r["arm"] == side)
            words = E.sides_of(row)[0][1]
            requests.append(E.replay_request(dict(row, seed=row["seed"] ^ WRONG_SEED_XOR),
                                             side, words))
    accepted = sum(E.verify(requests)) if requests else 0
    if accepted:
        return ["negative control: replay accepted %d of %d wrong-seed vectors"
                % (accepted, len(requests))]
    return []


# --- timing and decision ---------------------------------------------------------------

def restart_timing(rows, restart):
    """E07 medians, C, Q and skew validity, plus the E11 solo-balance gate."""
    timing = E.restart_timing(rows, restart)
    gfx, ptx = (timing["medians_ns"][s] for s in E.SIDES)
    timing["solo_larger_over_smaller"] = max(gfx, ptx) / min(gfx, ptx)
    timing["solo_balanced"] = E.within(gfx, ptx, 3, 2)
    timing["max_skew_ns"] = {arm: max(r["skew_ns"] for r in rows
                                      if r["arm"] == arm and r["block"] >= D.WARMUP_BLOCKS)
                             for arm in E.DUALS}
    timing["timing_valid"] = timing["timing_valid"] and timing["solo_balanced"]
    return timing


def comparability(cells):
    """Per restart: route solos within 1.10 per backend, embedded vk/gl solos within 1.25."""
    restarts = []
    for r in range(D.RESTARTS):
        a, b, c, d = (cells[name]["restarts"][r] for name in "ABCD")
        restarts.append({
            "restart": r,
            "vk_routes": E.solos_within(a, b, 11, 10),
            "gl_routes": E.solos_within(c, d, 11, 10),
            "embedded_vk_gl": E.solos_within(a, c, 5, 4),
            "native_over_embedded_vk": E.solo_ratios(b, a),
            "native_over_embedded_gl": E.solo_ratios(d, c),
            "embedded_gl_over_vk": E.solo_ratios(c, a)})
    comparable = all(x[k] for x in restarts for k in ("vk_routes", "gl_routes", "embedded_vk_gl"))
    return {"comparable": comparable, "restarts": restarts}


def decide(cells, comparable):
    """(verdict, why)."""
    labels = {name: cell["verdict"] for name, cell in cells.items()}
    why = ["cell %s: %s" % item for item in labels.items() if item[1] == INCONCLUSIVE]
    if why:
        return INCONCLUSIVE, why
    if not comparable:
        return INCONCLUSIVE, ["solo durations are not comparable"]
    if labels["A"] != E.COMPRESSION or labels["B"] != E.NOT_MET:
        return INCONCLUSIVE, ["positive control: Vulkan cells are A %s, B %s"
                              % (labels["A"], labels["B"])]
    why = ["GL embedded: %s; GL native: %s" % (labels["C"], labels["D"])]
    if labels["D"] == E.COMPRESSION:
        return FOLLOW_UP, why
    if labels["D"] == E.NOT_MET and labels["C"] == E.COMPRESSION:
        return TRANSFERS, why
    if labels["D"] == E.NOT_MET and labels["C"] == E.NOT_MET:
        return NO_TRANSFER, why
    return UNRESOLVED, why


def analyze(outdir, research=RESEARCH):
    outdir = Path(outdir)
    reasons, anomalies = [], []
    rows_of = load_collection(outdir, Path(research), reasons, anomalies)
    reasons.extend(E.check_outputs(rows_of))
    reasons.extend(check_negative_controls(rows_of))
    if reasons:
        return {"experiment": "e11", "verdict": INCONCLUSIVE, "reasons": reasons,
                "anomalies": anomalies}
    cells = {}
    for name, (gfx, route) in CELLS.items():
        cells[name] = dict(gfx=gfx, route=route, **E.condition_timing(
            [restart_timing(rows_of[r, gfx, route], r) for r in range(D.RESTARTS)]))
        anomalies.extend("cell %s restart%d: skew or solo-balance gate not met"
                         % (name, t["restart"])
                         for t in cells[name]["restarts"] if not t["timing_valid"])
    compared = comparability(cells)
    verdict, why = decide(cells, compared["comparable"])
    return {"experiment": "e11", "verdict": verdict, "why": why, "reasons": [],
            "conditions": cells, "comparability": compared, "anomalies": anomalies,
            "scope": SCOPE}


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("usage: python3 analyze.py OUTDIR")
    result = analyze(sys.argv[1])
    text = json.dumps(result, indent=1)
    (Path(sys.argv[1]) / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
