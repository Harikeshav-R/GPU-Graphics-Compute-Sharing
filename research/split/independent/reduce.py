#!/usr/bin/env python3
"""Independent E12 raw replay and reduction. Shares no code with split/run.py or the primary
analyzer. Schedule, CPU oracle, row replay and timing gates come from the E11 independent
reducer (bridge/independent); topology, provenance and the decision follow E12's protocol.

usage: reduce.py OUTDIR [--evidence JOB_DIR] [--source RESEARCH_DIR] [-o RESULT.json]

The recorded base revision must be E12's preregistered base commit.

The evidence directory (default: OUTDIR/..) holds job.log, run.stdout, run.stderr and
build.sha256, with manifest.sha256 there or one level higher. Every provenance hash and
on-node digest is verified, every manifest entry must equal the file in RESEARCH_DIR
(default: this checkout) and in source.tar.gz if retained, and base.ptx must be E07's.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

BASE_REVISION = "325188b603df1dbbfadfbe87f49fd6fa4f3ff5d6"
RESEARCH = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "e11_independent", RESEARCH / "bridge" / "independent" / "reduce.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

# cell: (logical devices, device index owning PTX, idle GL context)
CELLS = {"A": (1, 0, 0), "B": (2, 1, 0), "C": (1, 0, 1), "D": (2, 0, 0)}
WILLIAMS = ("ABDC", "BCAD", "CDBA", "DACB")
COMPARISONS = (("B", "A"), ("C", "A"), ("D", "A"), ("B", "D"))
BACKEND = ("host: backend=embedded launch=VK_NV_cuda_kernel_launch module=base.ptx "
           "function=chain output=host_coherent wait=fence")
# one line each, identical in all 16 processes: same GPU, driver, features and queue choice
CONFIG = ("host: device=", "host: ext_revision=", "host: cuda_cc=", "host: features ",
          "host: chosen ")
INCONCLUSIVE = E.INCONCLUSIVE
RETAINED, LOSS, NOT_ISOLATED, UNRESOLVED = (
    "Retained across split", "Split-associated loss",
    "Loss not isolated from device setup", "Unresolved")


def process_plan():
    """(name, cell, restart, position) in execution order."""
    return [(f"restart{r}/{c}", c, r, p)
            for r, cells in enumerate(WILLIAMS) for p, c in enumerate(cells)]


def check_stderr(text, cell, config, problems, name):
    """Gate lines of one process; returns the lines no gate accounts for."""
    devices, ptx_owner, idle_gl = CELLS[cell]
    lines = text.splitlines()

    def only(prefix):
        found = [l for l in lines if l.startswith(prefix)]
        if len(found) != 1:
            problems.append(f"{name}: {len(found)} '{prefix}' lines")
            return ""
        return found[0]

    def exactly(prefix, expected):
        found = [l for l in lines if l.startswith(prefix)]
        if found != expected:
            problems.append(f"{name}: '{prefix}' lines {found}, expected {expected}")

    exactly("host: mode=", ["host: mode=base route=compute"])
    exactly("host: uuid_match=", ["host: uuid_match=1"])
    exactly("host: backend=", [BACKEND])
    exactly("host: wrong_seed_rejected ",
            [f"host: wrong_seed_rejected side={s}" for s in ("gfx", "ptx")])
    exactly("split: cell=", [f"split: cell={cell} devices={devices} gfx_owner=0 "
                             f"ptx_owner={ptx_owner} idle_gl={idle_gl}"])
    exactly("split: distinct_devices=",
            ["split: distinct_devices=1 identical_config=1"] if devices == 2 else [])
    exactly("bridge: egl_uuid_match=",
            ["bridge: egl_uuid_match=1 gl_uuid_match=1"] if idle_gl else [])
    if idle_gl:
        if 'gl_vendor="NVIDIA Corporation"' not in only("bridge: gl_vendor="):
            problems.append(f"{name}: GL vendor")
    elif any(l.startswith("bridge: ") for l in lines):
        problems.append(f"{name}: GL context lines without an idle GL context")
    for prefix in CONFIG:
        config.setdefault(prefix, set()).add(only(prefix))
    config.setdefault("host: queue_family ", set()).add(
        tuple(l for l in lines if l.startswith("host: queue_family ")))
    if idle_gl:
        config.setdefault("bridge: gl_vendor=", set()).add(
            tuple(l for l in lines if l.startswith("bridge: gl_vendor=")))
    chosen = dict(t.split("=", 1) for t in only("host: chosen ").split() if "=" in t)
    if not (chosen.get("gfx_index") == chosen.get("ptx_index") == "0"
            and chosen.get("priority") == "1.0"
            and chosen.get("gfx_family") is not None and chosen.get("ptx_family") is not None
            and chosen["gfx_family"] != chosen["ptx_family"]):
        problems.append(f"{name}: queue choice {chosen}")
    if any("wrong_seed_accepted" in l or "output mismatch" in l for l in lines):
        problems.append(f"{name}: host reported an output failure")
    return [l for l in lines if not l.startswith(("host: ", "bridge: ", "split: "))]


def solo_ratios(top, bottom):
    return [{s: x["median_ns"][s] / y["median_ns"][s] for s in ("gfx", "ptx")}
            for x, y in zip(top, bottom)]


def decide(cells):
    """E12 verdict from {cell: [timing per restart]}."""
    labels = {c: E.cell_label(t) for c, t in cells.items()}
    comparable = {f"{a}_over_{b}_1.10": E.solo_comparable(cells[a], cells[b], 1.10)
                  for a, b in COMPARISONS}
    if (INCONCLUSIVE in labels.values() or not all(all(v) for v in comparable.values())
            or labels["A"] != E.CANDIDATE):
        verdict = INCONCLUSIVE
    elif labels["B"] == E.CANDIDATE:
        verdict = RETAINED
    elif labels["B"] == E.NOT_MET and labels["D"] == E.CANDIDATE:
        verdict = LOSS
    elif labels["B"] == E.NOT_MET and labels["D"] == E.NOT_MET:
        verdict = NOT_ISOLATED
    else:
        verdict = UNRESOLVED
    return labels, comparable, verdict


def check_evidence(evidence, outdir, source, provenance, problems):
    counts = {}
    hashes = provenance.get("sha256") or {}
    manifest_path = next((d / "manifest.sha256" for d in (evidence, evidence.parent)
                          if (d / "manifest.sha256").is_file()), evidence / "manifest.sha256")
    needed = [evidence / "job.log", evidence / "build.sha256", manifest_path]
    missing = [p.name for p in needed if not p.is_file()]
    if missing:
        problems.append(f"evidence missing: {missing}")
        return counts

    def files(label, digests, base):
        for rel, digest in digests.items():
            if not (base / rel).is_file() or E.sha(base / rel) != digest:
                problems.append(f"{label} mismatch: {rel}")
        counts[label] = len(digests)

    if (evidence / "SHA256SUMS").is_file():
        sums = E.listing(evidence / "SHA256SUMS")
        files("SHA256SUMS", sums, evidence)
        counts["not_in_SHA256SUMS"] = sorted(
            str(p.relative_to(evidence)) for p in evidence.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS" and str(p.relative_to(evidence)) not in sums)
    else:
        counts["SHA256SUMS"] = "absent"

    built = E.listing(evidence / "build.sha256")
    manifest = E.listing(manifest_path)
    # build outputs the attempt does not retain (binaries) can only be checked by name
    files("build.sha256", {k: v for k, v in built.items() if (evidence / k).is_file()}, evidence)
    archive = evidence / "source.tar.gz"
    if archive.is_file():
        with tarfile.open(archive) as tar:
            actual = {m.name.removeprefix("./"): hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                      for m in tar.getmembers() if m.isfile()}
        for rel, digest in manifest.items():
            if actual.get(rel) != digest:
                problems.append(f"manifest/snapshot mismatch: {rel}")
    # base-revision exists only in the staged copy: tie it to the recorded revision instead
    files("manifest", {k: v for k, v in manifest.items() if k != "base-revision"}, source)
    if manifest.get("base-revision") != hashlib.sha256(f"{BASE_REVISION}\n".encode()).hexdigest():
        problems.append("staged base-revision is not E12's base")
    if not (source / E.E07_PTX).is_file() or hashes.get("base.ptx") != E.sha(source / E.E07_PTX):
        problems.append("base.ptx differs from E07's")

    for rel, digest in hashes.items():
        key = rel[3:] if rel.startswith("../") else f"split/{rel}"
        known = [d for d in (manifest.get(key), built.get(rel)) if d]
        if not known or any(d != digest for d in known):
            problems.append(f"provenance hash unverified: {rel}")
    for rel in ("host", "base.ptx", "base.vert.spv", "base.frag.spv"):
        if rel not in hashes or rel not in built:
            problems.append(f"provenance/build lacks {rel}")
    for rel in ("run.py", "../base-revision"):
        if rel not in hashes:
            problems.append(f"provenance lacks {rel}")
    for stage in ("vert", "frag"):
        if hashes.get(f"base.{stage}.spv") != hashes.get(f"../domain/base.{stage}.spv"):
            problems.append(f"base.{stage}.spv differs from the frozen domain SPIR-V")
    counts["provenance"] = len(hashes)

    log = (evidence / "job.log").read_text(errors="replace")
    on_node = {name: digest for digest, name in
               re.findall(r"^([0-9a-f]{64})  (\S+)$", log, re.MULTILINE)}
    wanted = {f"out/{p.relative_to(outdir).as_posix()}": p
              for p in outdir.rglob("*") if p.is_file()}
    listed = {k for k in on_node if k.startswith("out/")}
    for rel in sorted(listed - set(wanted)):
        problems.append(f"job.log lists a missing output: {rel}")
    for rel, path in wanted.items():
        # summary files are written off-node after collection
        if rel == "out/summary.json" and rel not in on_node:
            continue
        if on_node.get(rel) != E.sha(path):
            problems.append(f"job.log digest mismatch: {rel}")
    for rel in ("run.stdout", "run.stderr"):
        if not (evidence / rel).is_file() or on_node.get(rel) != E.sha(evidence / rel):
            problems.append(f"job.log digest mismatch: {rel}")
    if re.findall(r"^run\.py exit: (.*)$", log, re.MULTILINE) != ["0"]:
        problems.append("job.log: run.py exit is not 0")
    counts["job.log_outputs"] = len(listed)
    return counts


def analyze(outdir, evidence=None, source=None):
    outdir = Path(outdir)
    problems, anomalies, clocks, config = [], [], [], {}
    status = json.loads((outdir / "status.json").read_text())
    provenance = json.loads((outdir / "provenance.json").read_text())
    plan = process_plan()
    names = [p[0] for p in plan]

    if (status.get("experiment"), provenance.get("experiment")) != ("e12", "e12"):
        problems.append("experiment id")
    if status.get("complete") is not True or status.get("error") is not None:
        problems.append(f"status incomplete: {status.get('error')}")
    protocol = provenance.get("protocol") or {}
    wanted = {"master_seed": 42, "mode": "base", "restarts": E.RESTARTS, "blocks": E.BLOCKS,
              "warmup_blocks": E.WARMUP, "rounds": E.ROUNDS, "cells": list(CELLS), "order": names}
    for key, value in wanted.items():
        if protocol.get(key) != value:
            problems.append(f"protocol.{key}")
    if not provenance.get("sha256"):
        problems.append("provenance has no sha256")
    if provenance.get("revision") != BASE_REVISION:
        problems.append(f"base revision {provenance.get('revision')}, expected {BASE_REVISION}")
    checked = None
    if evidence:
        checked = check_evidence(Path(evidence), outdir, Path(source or RESEARCH),
                                 provenance, problems)

    processes = status.get("processes") or []
    if [p.get("name") for p in processes] != names:
        problems.append("process set/order mismatch: " + str([p.get("name") for p in processes]))
    by_name = {p.get("name"): p for p in processes}
    expected_files = {f"{n}.{s}" for n in names for s in ("csv", "stderr")}
    found_files = {p.relative_to(outdir).as_posix() for p in outdir.rglob("*") if p.is_file()}
    extra = found_files - expected_files - {"status.json", "provenance.json", "summary.json"}
    if extra:
        problems.append(f"unexpected output files: {sorted(extra)}")

    data, words, previous_end = {}, 0, ""
    with tempfile.TemporaryDirectory() as scratch:
        oracle = E.Oracle(scratch)
        for name, cell, restart, position in plan:
            csv_path, err_path = outdir / f"{name}.csv", outdir / f"{name}.stderr"
            proc = by_name.get(name)
            if proc is None or not csv_path.is_file() or not err_path.is_file():
                problems.append(f"{name}: missing process record, csv or stderr")
                continue
            if [proc.get(k) for k in ("cell", "restart", "position")] != [cell, restart, position]:
                problems.append(f"{name}: status identity")
            if proc.get("exit") != 0 or proc.get("argv") != ["./host", cell]:
                problems.append(f"{name}: exit {proc.get('exit')} argv {proc.get('argv')}")
            if proc.get("rows") != E.BLOCKS * len(E.ARMS):
                problems.append(f"{name}: status rows {proc.get('rows')}")
            start, end = proc.get("launched_utc", ""), proc.get("ended_utc", "")
            if not (start and previous_end <= start <= end):
                problems.append(f"{name}: process timestamps overlap or unordered")
            previous_end = end
            for when in ("clocks_before", "clocks_after"):
                snap = E.check_clocks(proc.get(when), problems, f"{name} {when}")
                if snap:
                    clocks.append({"process": name, "when": when, **snap})
            if E.sha(csv_path) != proc.get("csv_sha256") or E.sha(err_path) != proc.get("stderr_sha256"):
                problems.append(f"{name}: csv/stderr hash")
            other = check_stderr(err_path.read_text(errors="replace"), cell, config, problems, name)
            anomalies += [f"{name}: stderr: {line}" for line in other]
            data[cell, restart], checked_words = E.load_rows(
                csv_path, restart, oracle, problems, name)
            words += checked_words
    for prefix, values in config.items():
        if len(values) > 1:
            problems.append(f"'{prefix}' line differs between processes")
    for column in ("name", "driver_version"):
        values = {v.strip() for snap in clocks for k, v in snap.items() if k.strip() == column}
        if len(values) > 1:
            problems.append(f"GPU {column} changed between snapshots")

    result = {"experiment": "e12", "revision": provenance.get("revision"),
              "rows_replayed": sum(map(len, data.values())), "words_replayed": words,
              "evidence_checks": checked, "problems": problems, "anomalies": anomalies,
              "clock_snapshots": clocks}
    if problems:
        result["verdict"] = INCONCLUSIVE
        return result
    cells = {c: [E.timing(data[c, r], anomalies, f"restart{r} {c}") for r in range(E.RESTARTS)]
             for c in CELLS}
    labels, comparable, verdict = decide(cells)
    result["cells"] = {c: {"label": labels[c], "restarts": cells[c]} for c in CELLS}
    result["comparability"] = comparable
    result["solo_ratios"] = {f"{a}_over_{b}": solo_ratios(cells[a], cells[b])
                             for a, b in COMPARISONS}
    result["verdict"] = verdict
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.outdir, args.evidence or args.outdir.resolve().parent, args.source)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")
    brief = {k: result[k] for k in ("verdict", "rows_replayed", "words_replayed", "evidence_checks")}
    brief["problem_count"] = len(result["problems"])
    brief["problems"] = result["problems"][:20]
    brief["cells"] = {c: {"label": v["label"],
                          **{k: [round(t[k], 4) for t in v["restarts"]]
                             for k in ("C", "Q", "solo_ratio")}}
                      for c, v in result.get("cells", {}).items()}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
