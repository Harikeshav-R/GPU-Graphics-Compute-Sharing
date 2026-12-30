#!/usr/bin/env python3
"""Independent E11 raw replay and reduction. Shares no code with run.py or the primary analyzer:
seeds and schedule are E07's (DOMAIN.md), the protocol is E11's preregistration.

usage: reduce.py OUTDIR [--evidence JOB_DIR] [--source RESEARCH_DIR] [-o RESULT.json]

The evidence directory (default: OUTDIR/..) holds job.log, run.stdout, run.stderr and
build.sha256, with manifest.sha256 there or one level higher. Every provenance hash and
on-node digest is verified, every manifest entry must equal the file in RESEARCH_DIR
(default: this checkout) and in source.tar.gz if retained, and base.ptx must be E07's.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path
from statistics import median

M64 = (1 << 64) - 1
ARMS = ("gfx", "ptx", "gp", "pg", "dual_gp", "dual_pg")
DUALS = ("dual_gp", "dual_pg")
HEADER = ["block", "arm", "seed", "gfx_rounds", "ptx_rounds", "elapsed_ns", "skew_ns",
          "gfx_checked", "ptx_checked", "words"]
LANES = (1, 32)  # graphics, compute
ROUNDS = 1048576
RESTARTS, BLOCKS, WARMUP = 4, 8, 2
POISON = 0xA5A5A5A5
CELLS = {"A": ("vk", "compute"), "B": ("vk", "native"),
         "C": ("gl", "compute"), "D": ("gl", "native")}
WILLIAMS = ("ABDC", "BCAD", "CDBA", "DACB")
E07_PTX = "domain/data/e07-attempt1/base.ptx"
CANDIDATE, NOT_MET, MIXED, INCONCLUSIVE = (
    "Candidate compression", "Criterion not met", "Mixed", "Inconclusive")


def out64(state):
    z = (state + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def schedule(restart):
    """E07 base rows of one restart: (block, arm, seed)."""
    for block in range(BLOCKS):
        key = out64((out64(42 + restart) + block) & M64)
        order, state = list(ARMS), key
        for i in range(5, 0, -1):
            j = out64(state) % (i + 1)
            state = (state + 0x9E3779B97F4A7C15) & M64
            order[i], order[j] = order[j], order[i]
        for arm in order:
            yield block, arm, out64((key + 1 + ARMS.index(arm)) & M64) & 0xFFFFFFFF


def active_sides(arm):
    return (0,) if arm == "gfx" else (1,) if arm == "ptx" else (0, 1)


def side_seed(seed, side):
    return seed ^ 0x80000000 if side == 0 else seed


class Oracle:
    def __init__(self, directory):
        library = Path(directory) / "oracle.so"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(Path(__file__).with_name("oracle.c")),
                        "-o", str(library)], check=True)
        self.lib = ctypes.CDLL(str(library))
        self.lib.chain32.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        self.cache = {}

    def chain(self, start, rounds):
        if (start, rounds) not in self.cache:
            out = (ctypes.c_uint32 * 32)()
            self.lib.chain32(start, rounds, out)
            self.cache[start, rounds] = list(out)
        return self.cache[start, rounds]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_plan():
    """(name, cell, gfx, route, restart, position) in execution order."""
    return [(f"restart{r}/{CELLS[c][0]}-{CELLS[c][1]}", c, *CELLS[c], r, p)
            for r, cells in enumerate(WILLIAMS) for p, c in enumerate(cells)]


def check_stderr(text, gfx, route, problems, name):
    """Gate lines of one process; returns the lines no gate accounts for."""
    lines = text.splitlines()

    def only(prefix):
        found = [l for l in lines if l.startswith(prefix)]
        if len(found) != 1:
            problems.append(f"{name}: {len(found)} '{prefix}' lines")
            return ""
        return found[0]

    def exact(prefix, line):
        if only(prefix) != line:
            problems.append(f"{name}: expected '{line}'")

    exact("host: mode=", f"host: mode=base route={route}")
    exact("bridge: gfx=", f"bridge: gfx={gfx} route={route}")
    exact("host: uuid_match=", "host: uuid_match=1")
    backend = only("host: backend=").split()
    if f"backend={'native' if route == 'native' else 'embedded'}" not in backend \
            or "module=base.ptx" not in backend:
        problems.append(f"{name}: backend line")
    chosen = dict(t.split("=", 1) for t in only("host: chosen ").split() if "=" in t)
    if not (chosen.get("gfx_index") == "0" and chosen.get("priority") == "1.0"
            and chosen.get("gfx_family") is not None and chosen.get("ptx_family") is not None
            and chosen["gfx_family"] != chosen["ptx_family"]
            and chosen.get("ptx_index") == ("native" if route == "native" else "0")):
        problems.append(f"{name}: queue choice {chosen}")
    for side in ("gfx", "ptx"):
        exact(f"host: wrong_seed_rejected side={side}", f"host: wrong_seed_rejected side={side}")
    if any("wrong_seed_accepted" in l or "output mismatch" in l for l in lines):
        problems.append(f"{name}: host reported an output failure")
    if gfx == "gl":
        exact("bridge: egl_uuid_match=", "bridge: egl_uuid_match=1 gl_uuid_match=1")
        if 'gl_vendor="NVIDIA Corporation"' not in only("bridge: gl_vendor="):
            problems.append(f"{name}: GL vendor")
    elif any(l.startswith(("bridge: egl_uuid_match", "bridge: gl_")) for l in lines):
        problems.append(f"{name}: GL context lines in a vk process")
    return [l for l in lines if not l.startswith(("host: ", "bridge: "))]


def check_clocks(snapshot, problems, what):
    try:
        rows = list(csv.reader([l for l in snapshot["output"].splitlines() if l.strip()],
                               skipinitialspace=True))
        ok = (snapshot["exit"] == 0 and len(rows) == 2 and len(rows[1]) == len(rows[0]) == 9
              and all(rows[1]) and rows[1][-1].strip() == "Disabled")
    except (KeyError, TypeError, AttributeError):
        ok = False
    if not ok:
        problems.append(f"{what}: incomplete or MIG clock snapshot")
        return None
    return dict(zip(rows[0], rows[1]))


def load_rows(path, restart, oracle, problems, name):
    """Replay every retained word; rows that parse are returned for timing."""
    with open(path, newline="") as handle:
        table = list(csv.reader(handle))
    wanted = list(schedule(restart))
    if not table or table[0] != HEADER:
        problems.append(f"{name}: header")
        return [], 0
    if len(table) - 1 != len(wanted):
        problems.append(f"{name}: {len(table) - 1} rows, expected {len(wanted)}")
    rows, words_checked, control = [], 0, []
    for number, (raw, (block, arm, seed)) in enumerate(zip(table[1:], wanted), 1):
        where = f"{name} row {number} ({arm} block {block})"
        try:
            record = dict(zip(HEADER, raw, strict=True))
            ints = {k: int(record[k]) for k in HEADER if k not in ("arm", "words")}
            words = [int(w) for w in record["words"].split(":")]
            if any(not 0 <= w <= 0xFFFFFFFF for w in words):
                raise ValueError("word range")
        except ValueError as error:
            problems.append(f"{where}: unparsable ({error})")
            continue
        if (ints["block"], record["arm"], ints["seed"]) != (block, arm, seed):
            problems.append(f"{where}: schedule/seed mismatch")
            continue
        sides = active_sides(arm)
        if (ints["gfx_rounds"], ints["ptx_rounds"]) != (ROUNDS, ROUNDS):
            problems.append(f"{where}: rounds")
        if (ints["gfx_checked"], ints["ptx_checked"]) != tuple(
                LANES[s] if s in sides else 0 for s in (0, 1)):
            problems.append(f"{where}: checked counts")
        elapsed, skew = ints["elapsed_ns"], ints["skew_ns"]
        if elapsed <= 0 or not 0 <= skew <= elapsed or (arm not in DUALS and skew):
            problems.append(f"{where}: timing elapsed={elapsed} skew={skew}")
        if len(words) != sum(LANES[s] for s in sides):
            problems.append(f"{where}: word count {len(words)}")
            continue
        offset = 0
        for side in sides:
            chunk = words[offset:offset + LANES[side]]
            offset += LANES[side]
            expected = oracle.chain(side_seed(seed, side), ROUNDS)[:LANES[side]]
            if POISON in expected:
                problems.append(f"{where}: expected word equals poison")
            if chunk != expected:
                bad = next(i for i, (a, b) in enumerate(zip(chunk, expected)) if a != b)
                problems.append(f"{where}: side {side} replay differs first at word {bad}")
            words_checked += len(chunk)
        rows.append({"block": block, "arm": arm, "elapsed": elapsed, "skew": skew})
        control.append((block, arm, seed, words))
    negative_control(oracle, restart, control, problems, name)
    return rows, words_checked


def negative_control(oracle, restart, rows_words, problems, name):
    """A process's first gfx and ptx solo vectors must not replay under seed s ^ 0x40000000."""
    for side, arm in enumerate(("gfx", "ptx")):
        found = next(((seed, words) for _, a, seed, words in rows_words if a == arm), None)
        if found is None:
            problems.append(f"{name}: negative control has no {arm} row")
            continue
        seed, words = found
        if words == oracle.chain(side_seed(seed, side) ^ 0x40000000, ROUNDS)[:LANES[side]]:
            problems.append(f"{name}: negative control: wrong seed accepted for {arm}")


def within(a, b, factor):
    return max(a, b) <= factor * min(a, b)


def timing(rows, anomalies, name):
    measured = [r for r in rows if r["block"] >= WARMUP]
    med = {a: median(r["elapsed"] for r in measured if r["arm"] == a) for a in ARMS}
    for r in rows:
        if r["block"] < WARMUP and r["elapsed"] > 1.5 * med[r["arm"]]:
            anomalies.append(f"{name}: warm-up outlier block {r['block']} {r['arm']} {r['elapsed']} ns")
    dual = max(med["dual_gp"], med["dual_pg"])
    c = dual / min(med["gp"], med["pg"])
    q = dual / (med["gfx"] + med["ptx"])
    limit = 0.10 * min(med["gfx"], med["ptx"])
    good = {a: sum(r["skew"] < limit for r in measured if r["arm"] == a) for a in DUALS}
    return {"median_ns": med, "C": c, "Q": q, "compresses": c <= 0.80 and q <= 0.80,
            "skew_ok_rows": good, "skew_ok": all(n >= 5 for n in good.values()),
            "max_skew_ns": {a: max(r["skew"] for r in measured if r["arm"] == a) for a in DUALS},
            "solo_ratio": max(med["gfx"], med["ptx"]) / min(med["gfx"], med["ptx"]),
            "solo_balanced": within(med["gfx"], med["ptx"], 1.5)}


def cell_label(restarts):
    if not all(t["skew_ok"] and t["solo_balanced"] for t in restarts):
        return INCONCLUSIVE
    count = sum(t["compresses"] for t in restarts)
    return CANDIDATE if count == len(restarts) else NOT_MET if not count else MIXED


def solo_comparable(first, second, factor):
    return [all(within(x["median_ns"][s], y["median_ns"][s], factor) for s in ("gfx", "ptx"))
            for x, y in zip(first, second)]


def decide(cells):
    """E11 verdict from {cell: [timing per restart]}."""
    labels = {c: cell_label(t) for c, t in cells.items()}
    comparable = {"vk_routes_1.10": solo_comparable(cells["A"], cells["B"], 1.10),
                  "gl_routes_1.10": solo_comparable(cells["C"], cells["D"], 1.10),
                  "embedded_vk_gl_1.25": solo_comparable(cells["A"], cells["C"], 1.25)}
    if (INCONCLUSIVE in labels.values() or not all(all(v) for v in comparable.values())
            or labels["A"] != CANDIDATE or labels["B"] != NOT_MET):
        verdict = INCONCLUSIVE
    elif labels["D"] == CANDIDATE:
        verdict = "Native GL candidate: follow-up required"
    elif labels["C"] == CANDIDATE and labels["D"] == NOT_MET:
        verdict = "Contrast transfers"
    elif labels["C"] == NOT_MET and labels["D"] == NOT_MET:
        verdict = "No transfer under test"
    else:
        verdict = "Unresolved"
    return labels, comparable, verdict


def listing(path):
    pairs = (l.split(maxsplit=1) for l in path.read_text().splitlines() if l.strip())
    return {name.removeprefix("./"): digest for digest, name in pairs}


def check_evidence(evidence, outdir, source, hashes, problems):
    counts = {}
    needed = [evidence / n for n in ("job.log", "build.sha256")]
    manifest_path = next((d / "manifest.sha256" for d in (evidence, evidence.parent)
                          if (d / "manifest.sha256").is_file()), evidence / "manifest.sha256")
    missing = [p.name for p in [*needed, manifest_path] if not p.is_file()]
    if missing:
        problems.append(f"evidence missing: {missing}")
        return counts

    def files(label, digests, base):
        for rel, digest in digests.items():
            if not (base / rel).is_file() or sha(base / rel) != digest:
                problems.append(f"{label} mismatch: {rel}")
        counts[label] = len(digests)

    if (evidence / "SHA256SUMS").is_file():
        sums = listing(evidence / "SHA256SUMS")
        files("SHA256SUMS", sums, evidence)
        counts["not_in_SHA256SUMS"] = sorted(
            str(p.relative_to(evidence)) for p in evidence.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS" and str(p.relative_to(evidence)) not in sums)
    else:
        counts["SHA256SUMS"] = "absent"

    built = listing(evidence / "build.sha256")
    manifest = listing(manifest_path)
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
    files("manifest", manifest, source)
    if not (source / E07_PTX).is_file() or hashes.get("base.ptx") != sha(source / E07_PTX):
        problems.append("base.ptx differs from E07's")

    for rel, digest in hashes.items():
        key = rel[3:] if rel.startswith("../") else f"bridge/{rel}"
        known = [d for d in (manifest.get(key), built.get(rel)) if d]
        if not known or any(d != digest for d in known):
            problems.append(f"provenance hash unverified: {rel}")
    for rel in ("host", "base.ptx", "base.vert.spv", "base.frag.spv"):
        if rel not in hashes or rel not in built:
            problems.append(f"provenance/build lacks {rel}")
    for stage in ("vert", "frag"):
        if hashes.get(f"base.{stage}.spv") != hashes.get(f"../domain/base.{stage}.spv"):
            problems.append(f"base.{stage}.spv differs from the frozen domain SPIR-V")
    counts["provenance"] = len(hashes)

    log = (evidence / "job.log").read_text(errors="replace")
    on_node = {name: digest for digest, name in
               re.findall(r"^([0-9a-f]{64})  (\S+)$", log, re.MULTILINE)}
    wanted = {f"out/{p.relative_to(outdir)}": p for p in outdir.rglob("*") if p.is_file()}
    listed = {k for k in on_node if k.startswith("out/")}
    for rel in sorted(listed - set(wanted)):
        problems.append(f"job.log lists a missing output: {rel}")
    for rel, path in wanted.items():
        # summary files are written off-node after collection
        if rel == "out/summary.json" and rel not in on_node:
            continue
        if on_node.get(rel) != sha(path):
            problems.append(f"job.log digest mismatch: {rel}")
    for rel in ("run.stdout", "run.stderr"):
        if not (evidence / rel).is_file() or on_node.get(rel) != sha(evidence / rel):
            problems.append(f"job.log digest mismatch: {rel}")
    if len(re.findall(r"^run\.py exit: 0$", log, re.MULTILINE)) != 1:
        problems.append("job.log: run.py exit is not 0")
    counts["job.log_outputs"] = len(listed)
    return counts


def analyze(outdir, evidence=None, source=None):
    outdir = Path(outdir)
    problems, anomalies, clocks = [], [], []
    status = json.loads((outdir / "status.json").read_text())
    provenance = json.loads((outdir / "provenance.json").read_text())
    plan = process_plan()
    names = [p[0] for p in plan]

    if (status.get("experiment"), provenance.get("experiment")) != ("e11", "e11"):
        problems.append("experiment id")
    if status.get("complete") is not True or status.get("error") is not None:
        problems.append(f"status incomplete: {status.get('error')}")
    protocol = provenance.get("protocol") or {}
    wanted = {"master_seed": 42, "mode": "base", "restarts": RESTARTS, "blocks": BLOCKS,
              "warmup_blocks": WARMUP, "rounds": ROUNDS,
              "cells": {c: list(v) for c, v in CELLS.items()}, "order": names}
    for key, value in wanted.items():
        if protocol.get(key) != value:
            problems.append(f"protocol.{key}")
    hashes = provenance.get("sha256") or {}
    if not hashes:
        problems.append("provenance has no sha256")
    checked = None
    if evidence:
        checked = check_evidence(Path(evidence), outdir,
                                 Path(source or Path(__file__).resolve().parents[2]),
                                 hashes, problems)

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
        oracle = Oracle(scratch)
        for name, cell, gfx, route, restart, position in plan:
            csv_path, err_path = outdir / f"{name}.csv", outdir / f"{name}.stderr"
            proc = by_name.get(name)
            if proc is None or not csv_path.is_file() or not err_path.is_file():
                problems.append(f"{name}: missing process record, csv or stderr")
                continue
            if [proc.get(k) for k in ("cell", "gfx", "route", "restart", "position")] != \
                    [cell, gfx, route, restart, position]:
                problems.append(f"{name}: status identity")
            if proc.get("exit") != 0 or proc.get("argv") != ["./host", "base", route, gfx]:
                problems.append(f"{name}: exit {proc.get('exit')} argv {proc.get('argv')}")
            if proc.get("rows") != BLOCKS * len(ARMS):
                problems.append(f"{name}: status rows {proc.get('rows')}")
            start, end = proc.get("launched_utc", ""), proc.get("ended_utc", "")
            if not (start and previous_end <= start <= end):
                problems.append(f"{name}: process timestamps overlap or unordered")
            previous_end = end
            for when in ("clocks_before", "clocks_after"):
                snap = check_clocks(proc.get(when), problems, f"{name} {when}")
                if snap:
                    clocks.append({"process": name, "when": when, **snap})
            if sha(csv_path) != proc.get("csv_sha256") or sha(err_path) != proc.get("stderr_sha256"):
                problems.append(f"{name}: csv/stderr hash")
            other = check_stderr(err_path.read_text(errors="replace"), gfx, route, problems, name)
            anomalies += [f"{name}: stderr: {line}" for line in other]
            data[cell, restart], checked_words = load_rows(csv_path, restart, oracle, problems, name)
            words += checked_words
    for column in ("name", "driver_version"):
        values = {v.strip() for snap in clocks for k, v in snap.items() if k.strip() == column}
        if len(values) > 1:
            problems.append(f"GPU {column} changed between snapshots")

    result = {"experiment": "e11", "rows_replayed": sum(map(len, data.values())),
              "words_replayed": words, "evidence_checks": checked, "problems": problems,
              "anomalies": anomalies, "clock_snapshots": clocks}
    if problems:
        result["verdict"] = INCONCLUSIVE
        return result
    cells = {c: [timing(data[c, r], anomalies, f"restart{r} {c}") for r in range(RESTARTS)]
             for c in CELLS}
    labels, comparable, verdict = decide(cells)
    result["cells"] = {c: {"gfx": CELLS[c][0], "route": CELLS[c][1], "label": labels[c],
                           "restarts": cells[c]} for c in CELLS}
    result["comparability"] = comparable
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
