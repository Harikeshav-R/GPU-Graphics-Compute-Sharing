#!/usr/bin/env python3
"""Independent E09/E09b reducer, written from PRESSURE.md (and its amendments), the file
formats of run.py and host.cpp's output, without reading any primary analyzer.

    python3 -B reduce.py OUTDIR [--evidence DIR] [--out FILE]

OUTDIR holds status.json, provenance.json, lock.json and <process>.csv/.stderr. With
--evidence, DIR/SHA256SUMS is verified too. Exit 1 on any global failure.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from statistics import median

M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
ARMS = ("gfx", "ptx", "gp", "pg", "dual_gp", "dual_pg")
DUALS = ("dual_gp", "dual_pg")
HEADER = ("block,arm,seed,width,blocks,gfx_rounds,ptx_rounds,path,shared,"
          "elapsed_ns,skew_ns,ready_ns,gfx_checked,ptx_checked,words")
FIELDS = HEADER.split(",")
PROCESSES = ("pilot", "restart0", "restart1", "restart2", "restart3")
MEASURED = range(2, 8)
RESERVED = 49152
INIT_GFX = {64: 262144, 256: 65536}
INIT_PTX = {1: 262144, 16: 262144, 256: 131072, 1024: 32768}
STUDIES = {
    "e09": {"blocks": (1, 16, 256), "paths": ("inline", "transition", "deferred"),
            "shared": (0,), "references": (16, 256)},
    "e09b": {"blocks": (1024,), "paths": ("deferred",), "shared": (0, RESERVED), "references": ()},
}
WIDTHS = (64, 256)
HASH_KEYS = ("host", "wide.ptx", "run.py", "host.cpp", "graphics.cpp", "ptx.cpp", "common.hpp",
             "oracle.hpp", "build.sh", "../queue/run.py", "../queue/analyze.py",
             "../domain/wide.cu", "../domain/wide.frag.spv", "../domain/base.vert.spv")
BACKEND = ("host: backend=embedded launch=VK_NV_cuda_kernel_launch module=wide.ptx "
           "function=chain output=host_coherent wait=fence")
CHOSEN = re.compile(r"host: chosen gfx_family=(\d+) gfx_index=0 ptx_family=(\d+) "
                    r"ptx_index=0 priority=1\.0")


# --- schedule -------------------------------------------------------------------------------

def out(state):
    z = (state + GOLDEN) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def stream(state):
    while True:
        yield out(state)
        state = (state + GOLDEN) & M64


def key(restart, block):
    return out((out(42 + restart) + block) & M64)


def shuffled(items, rng):
    items = list(items)
    for i in range(len(items) - 1, 0, -1):
        j = next(rng) % (i + 1)
        items[i], items[j] = items[j], items[i]
    return items


def cells(study):
    s = STUDIES[study]
    return ([(w, b, p, m, False) for w in WIDTHS for b in s["blocks"] for p in s["paths"]
             for m in s["shared"]]
            + [(256, b, "inline", 0, True) for b in s["references"]])


def conditioning(process):
    """Request tuples in the order of the first nine CSV columns."""
    rng = stream(key(process, 100))
    return [(100 + i, ("gfx", "ptx")[i % 2], next(rng) & 0xFFFFFFFF, 256, 256, 65536, 65536,
             "deferred", 0) for i in range(24)]


def pilot_levels(study):
    return ([("gfx", w, w, 256, INIT_GFX[w], INIT_PTX[256]) for w in WIDTHS]
            + [("ptx", b, 256, b, INIT_GFX[256], INIT_PTX[b]) for b in STUDIES[study]["blocks"]])


def pilot_schedule(study):
    rng = stream(key(4, 200))
    requests = conditioning(4)
    for side, _, width, blocks, gfx_rounds, ptx_rounds in pilot_levels(study):
        requests += [(200 + i, side, next(rng) & 0xFFFFFFFF, width, blocks, gfx_rounds,
                      ptx_rounds, "deferred", 0) for i in range(7)]
    return requests


def restart_schedule(study, restart, locked):
    requests = conditioning(restart)
    for block in range(8):
        k = key(restart, block)
        seeds = {arm: out((k + 1 + a) & M64) & 0xFFFFFFFF for a, arm in enumerate(ARMS)}
        rng = stream(out((k + 7) & M64))
        for width, blocks, path, shared, reference in shuffled(cells(study), rng):
            label = block + 8 if reference else block
            rounds = ((65536, 65536) if reference else
                      (locked["gfx"].get(width), locked["ptx"].get(blocks)))
            requests += [(label, arm, seeds[arm], width, blocks) + rounds + (path, shared)
                         for arm in shuffled(ARMS, rng)]
    return requests


def recompute_lock(study, rows, problems):
    locked = {"gfx": {}, "ptx": {}}
    at = 24
    for side, level, _, _, gfx_rounds, ptx_rounds in pilot_levels(study):
        group = rows[at:at + 7]
        at += 7
        if len(group) != 7 or any(r is None or r["arm"] != side for r in group):
            problems.append(f"pilot: calibration rows missing for {side} {level}")
            continue
        m = int(median(r["elapsed_ns"] for r in group[2:]))
        init = gfx_rounds if side == "gfx" else ptx_rounds
        if m <= 0:
            problems.append(f"pilot: non-positive calibration median for {side} {level}")
            continue
        locked[side][level] = min(1048576, max(4096, (init * 3000000 + m // 2) // m))
    return locked


# --- global validity ------------------------------------------------------------------------

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path, problems):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        problems.append(f"{path.name}: {type(error).__name__}")
        return {}


def check_clocks(snapshot, what, problems):
    try:
        table = [r for r in csv.reader(snapshot["output"].splitlines(), skipinitialspace=True) if r]
        ok = (snapshot["exit"] == 0 and len(table) == 2 and len(table[0]) == len(table[1]) == 9
              and all(v.strip() for v in table[1]) and table[1][8].strip() == "Disabled")
    except (KeyError, TypeError, AttributeError, csv.Error):
        ok = False
    if not ok:
        problems.append(f"{what}: bad or MIG clock snapshot")


def check_stderr(text, name, problems):
    lines = text.splitlines()
    for need in ("host: uuid_match=1", BACKEND, "host: wrong_seed_rejected side=gfx",
                 "host: wrong_seed_rejected side=ptx"):
        if need not in lines:
            problems.append(f"{name}: stderr lacks '{need}'")
    chosen = [l for l in lines if l.startswith("host: chosen ")]
    matches = [CHOSEN.fullmatch(l) for l in chosen]
    if not chosen or any(m is None or m[1] == m[2] for m in matches):
        problems.append(f"{name}: stderr queue choice {chosen}")
    for line in lines:
        if line.startswith(("host: wrong_seed_accepted", "host: output mismatch",
                            "host: bad input line")):
            problems.append(f"{name}: forbidden stderr '{line}'")


def check_status(status, study, problems):
    if status.get("study") != study or status.get("complete") is not True or status.get("error"):
        problems.append("status.json: not a complete, error-free run of this study")
    records = status.get("processes", [])
    if [p.get("name") for p in records] != list(PROCESSES):
        problems.append("status.json: processes are not pilot, restart0..3")
    return {p.get("name"): p for p in records}


def check_provenance(study, provenance, lock, problems):
    want = {"master_seed": 42, "restarts": 4, "blocks": 8, "warmup_blocks": 2,
            "conditioning_rows": 24, "calibration_rows": 7, "calibration_discard": 2,
            "target_ns": 3000000, "round_limits": [4096, 1048576],
            "cells": [list(c) for c in cells(study)]}
    if provenance.get("study") != study or provenance.get("protocol") != want:
        problems.append("provenance.json: study or protocol differs")
    hashes = provenance.get("sha256")
    hashes = hashes if isinstance(hashes, dict) else {}
    missing = [k for k in HASH_KEYS if k not in hashes]
    malformed = [k for k, v in hashes.items() if not re.fullmatch(r"[0-9a-f]{64}", str(v))]
    if missing or malformed:
        problems.append(f"provenance.json: hashes missing {missing} malformed {malformed}")
    if lock.get("sha256") != hashes:
        problems.append("lock.json: sha256 differs from provenance")


def check_evidence(directory, problems):
    """SHA256SUMS of an evidence bundle."""
    try:
        listed = [l.split(maxsplit=1) for l in (directory / "SHA256SUMS").read_text().splitlines() if l]
    except OSError as error:
        problems.append(f"SHA256SUMS: {type(error).__name__}")
        return 0
    for digest, name in listed:
        path = directory / name.lstrip("*")
        if not path.is_file() or sha(path) != digest:
            problems.append(f"SHA256SUMS mismatch: {name}")
    return len(listed)


# --- rows and replay ------------------------------------------------------------------------

def parse(line):
    f = line.split(",")
    if len(f) != len(FIELDS):
        raise ValueError("field count")
    row = {}
    for name, value in zip(FIELDS, f):
        if name in ("arm", "path"):
            row[name] = value
            continue
        parts = value.split(":") if name == "words" else [value]
        if not all(p.isascii() and p.isdigit() for p in parts):
            raise ValueError(f"non-integer {name}")
        row[name] = [int(p) for p in parts] if name == "words" else int(value)
    if any(w > 0xFFFFFFFF for w in row["words"]):
        raise ValueError("word range")
    return row


def active_sides(arm):
    return (True, False) if arm == "gfx" else (False, True) if arm == "ptx" else (True, True)


def load_process(directory, name, record, requests, problems, replays):
    """Rows aligned with requests; None where a row is missing or does not answer its request."""
    rows = [None] * len(requests)
    try:
        raw = {s: (directory / f"{name}.{s}").read_bytes() for s in ("csv", "stderr")}
    except OSError as error:
        problems.append(f"{name}: {type(error).__name__}")
        return rows
    for suffix, data in raw.items():
        if record.get(f"{suffix}_sha256") != hashlib.sha256(data).hexdigest():
            problems.append(f"{name}: {suffix} hash differs from status.json")
    if record.get("exit") != 0 or record.get("argv") != ["./host"]:
        problems.append(f"{name}: exit or argv")
    for when in ("clocks_before", "clocks_after"):
        check_clocks(record.get(when), f"{name} {when}", problems)
    check_stderr(raw["stderr"].decode(errors="replace"), name, problems)

    lines = raw["csv"].decode(errors="replace").splitlines()
    if not lines or lines[0] != HEADER:
        problems.append(f"{name}: CSV header")
        return rows
    if len(lines) - 1 != len(requests) or record.get("rows") != len(requests):
        problems.append(f"{name}: {len(lines) - 1} rows (status {record.get('rows')}), "
                        f"expected {len(requests)}")
    for number, line in enumerate(lines[1:]):
        where = f"{name} row {number + 1}"
        try:
            row = parse(line)
        except ValueError as error:
            problems.append(f"{where}: {error}")
            continue
        if number >= len(requests) or tuple(row[n] for n in FIELDS[:9]) != requests[number]:
            problems.append(f"{where}: schedule mismatch")
            continue
        gfx, ptx = active_sides(row["arm"])
        width = row["width"]
        if (row["gfx_checked"], row["ptx_checked"]) != (width * width * gfx,
                                                        row["blocks"] * 256 * ptx):
            problems.append(f"{where}: checked counts")
        elapsed, ready, skew = row["elapsed_ns"], row["ready_ns"], row["skew_ns"]
        if (elapsed <= 0 or ready < elapsed or skew > elapsed
                or (ready != elapsed and (not gfx or row["path"] == "inline"))
                or (skew and row["arm"] not in DUALS)):
            problems.append(f"{where}: timing elapsed={elapsed} ready={ready} skew={skew}")
        words = row.pop("words")
        if len(words) != 256 * (gfx + ptx):
            problems.append(f"{where}: word count {len(words)}")
        else:
            if gfx:
                replays.append((where, "gfx", row["seed"] ^ 0x80000000, row["gfx_rounds"], width,
                                words[:256]))
            if ptx:
                replays.append((where, "ptx", row["seed"], row["ptx_rounds"], 256, words[-256:]))
        rows[number] = row
    return rows


def replay(replays, problems):
    """Recompute every retained word; equal (seed, rounds) chains are computed once."""
    keys = sorted({(seed, rounds) for _, _, seed, rounds, _, _ in replays})
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "oracle.so"
        native = "-mcpu=native" if sys.platform == "darwin" else "-march=native"
        subprocess.run(["cc", "-O3", native, "-shared", "-fPIC",
                        str(Path(__file__).with_name("oracle.c")), "-o", str(lib)], check=True)
        chain256 = ctypes.CDLL(str(lib)).chain256
        buffer = ctypes.c_uint32 * 256
        chain256.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]

        def run(k):
            result = buffer()
            chain256(k[0], k[1], result)
            return list(result)

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            chains = dict(zip(keys, pool.map(run, keys)))
    expected = {}
    for where, side, seed, rounds, width, words in replays:
        k = (side, seed, rounds, width)
        if k not in expected:
            x = chains[seed, rounds]
            # Word i sits at (i % width, i // width). wide.frag indexes fragments as
            # y*256 + x at every width; ptx (width passed as 256) indexes lanes directly.
            expected[k] = [x[i % width] ^ (i // width * 256 + i % width) for i in range(256)]
        if words != expected[k]:
            bad = next(i for i, (a, b) in enumerate(zip(words, expected[k])) if a != b)
            problems.append(f"{where}: {side} replay differs first at word {bad}")
    return {"sides": len(replays), "words": 256 * len(replays), "chains": len(keys)}


# --- estimands ------------------------------------------------------------------------------

def cell_restart(rows, cell):
    width, blocks, path, shared, reference = cell
    labels = [b + 8 * reference for b in MEASURED]
    groups = {arm: [] for arm in ARMS}
    for row in rows:
        if (row and row["block"] in labels and (row["width"], row["blocks"], row["path"],
                                                  row["shared"]) == (width, blocks, path, shared)):
            groups[row["arm"]].append(row)
    if any(len(g) != 6 for g in groups.values()):
        return None
    med = {t: {a: Fraction(median(Fraction(r[t]) for r in g)) for a, g in groups.items()}
           for t in ("elapsed_ns", "ready_ns")}
    elapsed = med["elapsed_ns"]
    solo = (elapsed["gfx"], elapsed["ptx"])
    result = {"median": med, "slow_dual": {}, "C": {}, "Q": {}}
    for t, m in med.items():
        slow = max(m[a] for a in DUALS)
        fast, total = min(m["gp"], m["pg"]), m["gfx"] + m["ptx"]
        if fast <= 0 or total <= 0:
            return None
        result["slow_dual"][t], result["C"][t], result["Q"][t] = slow, slow / fast, slow / total
    result["skew_ok_rows"] = {a: sum(10 * r["skew_ns"] < min(solo) for r in groups[a])
                              for a in DUALS}
    result["skew_ok"] = all(n >= 5 for n in result["skew_ok_rows"].values())
    result["solo_in_range"] = all(2400000 <= v <= 3600000 for v in solo)
    result["balanced"] = min(solo) > 0 and max(solo) / min(solo) <= Fraction(5, 4)
    result["eligible"] = result["skew_ok"] and result["solo_in_range"] and result["balanced"]
    limit = Fraction(4, 5)
    result["compresses"] = (result["C"]["elapsed_ns"] <= limit
                            and result["Q"]["elapsed_ns"] <= limit)
    return result


def all_restarts(results, field="eligible"):
    return all(r is not None and r[field] for r in results)


def cell_verdict(results, failed):
    if failed or not all_restarts(results):
        return "Inconclusive"
    n = sum(r["compresses"] for r in results)
    return "Candidate compression" if n == 4 else "Criterion not met" if not n else "Mixed"


def ratios(numerator, denominator, pick):
    return [pick(a) / pick(b) if a and b and pick(b) else None
            for a, b in zip(numerator, denominator)]


def material(values, conclusive, label):
    if not conclusive:
        return "Inconclusive"
    return label if all(v <= Fraction(9, 10) for v in values) else "Not material"


def comparisons(study, table, failed):
    found = []
    if study == "e09":
        for width in WIDTHS:
            for blocks in STUDIES[study]["blocks"]:
                base = table[width, blocks, "inline", 0, False]
                for path in ("transition", "deferred"):
                    other = table[width, blocks, path, 0, False]
                    ok = not failed and all_restarts(base) and all_restarts(other)
                    entry = {"width": width, "blocks": blocks, "path": path}
                    for t in ("elapsed_ns", "ready_ns"):
                        values = ratios(other, base, lambda r: r["slow_dual"][t])
                        entry[t] = {"ratio": values,
                                    "verdict": material(values, ok, "Material improvement")}
                    found.append(entry)
    else:
        for width in WIDTHS:
            base = table[width, 1024, "deferred", 0, False]
            other = table[width, 1024, "deferred", RESERVED, False]
            ok = not failed and all_restarts(base) and all_restarts(other, "skew_ok")
            values = ratios(other, base, lambda r: r["slow_dual"]["ready_ns"])
            found.append({"width": width, "ready_ratio": values,
                          "ptx_solo_penalty": ratios(other, base,
                                                     lambda r: r["median"]["elapsed_ns"]["ptx"]),
                          "verdict": material(values, ok, "Material benefit")})
    return found


# --- main -----------------------------------------------------------------------------------

def analyze(directory, evidence=None):
    problems, replays = [], []
    status = load_json(directory / "status.json", problems)
    provenance = load_json(directory / "provenance.json", problems)
    lock = load_json(directory / "lock.json", problems)
    study = provenance.get("study", status.get("study"))
    if study not in STUDIES:
        raise SystemExit(f"reduce: no recognisable study in {directory}: {problems}")
    records = check_status(status, study, problems)
    check_provenance(study, provenance, lock, problems)
    listed = check_evidence(evidence, problems) if evidence else None

    requests = pilot_schedule(study)
    pilot = load_process(directory, "pilot", records.get("pilot", {}), requests, problems, replays)
    locked = recompute_lock(study, pilot, problems)
    recorded = {"gfx_rounds": {str(k): v for k, v in locked["gfx"].items()},
                "ptx_rounds": {str(k): v for k, v in locked["ptx"].items()}}
    if any(lock.get(k) != v for k, v in recorded.items()):
        problems.append(f"lock.json: rounds differ from recomputed {recorded}")
    restarts = []
    for i in range(4):
        name = f"restart{i}"
        restarts.append(load_process(directory, name, records.get(name, {}),
                                     restart_schedule(study, i, locked), problems, replays))
    counts = replay(replays, problems)

    table = {cell: [cell_restart(rows, cell) for rows in restarts] for cell in cells(study)}
    failed = bool(problems)
    return {
        "study": study,
        "global_valid": not failed,
        "problems": problems,
        "locked": recorded,
        "replay": counts,
        "sha256sums_entries": listed,
        "cells": [dict(zip(("width", "blocks", "path", "shared", "reference"), cell),
                       verdict=None if cell[4] else cell_verdict(results, failed),
                       restarts=results) for cell, results in table.items()],
        "comparisons": comparisons(study, table, failed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.outdir, args.evidence)
    text = json.dumps(result, indent=1, default=float) + "\n"
    if args.out:
        args.out.write_text(text)
    brief = {k: result[k] for k in ("study", "global_valid", "locked", "replay")}
    brief["problems"] = result["problems"][:20]
    brief["problem_count"] = len(result["problems"])
    brief["cells"] = [[c["width"], c["blocks"], c["path"], c["shared"], c["verdict"]]
                      for c in result["cells"] if not c["reference"]]
    brief["comparisons"] = result["comparisons"]
    print(json.dumps(brief, default=float))
    sys.exit(0 if result["global_valid"] else 1)


if __name__ == "__main__":
    main()
