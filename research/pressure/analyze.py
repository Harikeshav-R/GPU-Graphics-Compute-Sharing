#!/usr/bin/env python3
"""E09 and E09b analysis. Usage: python3 -B analyze.py OUTDIR   (writes OUTDIR/summary.json)

Global validity: complete five-process run, host gates in every log, file hashes, protocol,
pilot lock recomputed from the pilot rows, the exact request schedule, row shape and timing
consistency, and every retained word replayed on the CPU (replay.cpp, built once per run
with $CXX or c++). Any failure makes every verdict Inconclusive.

Timings are per restart medians of the six measured blocks (2-7) of one cell and arm.
slower dual = max of the two dual orders, faster serial = min of the two serial orders,
C = slower dual / faster serial, Q = slower dual / (gfx solo + ptx solo), on elapsed_ns
(verdicts) and on ready_ns (descriptive).

A cell is eligible in a restart if both solo medians are within 2.4-3.6 ms, within a factor
1.25 of each other, and in each dual order at least 5 of 6 rows have skew below 10% of the
shorter solo median. Cell verdict: Inconclusive unless eligible in all four restarts; then
Candidate compression (C and Q <= 0.8 in all four), Criterion not met (in none) or Mixed.
The E08 reference cells are descriptive.

e09, per width and block count, transition and deferred each against inline: material
improvement (of elapsed_ns and, separately, ready_ns) if the slower dual ratio is <= 0.90 in
all four restarts; Inconclusive unless both cells are eligible in all four.

e09b, per width, shared 49152 against 0: material benefit if the slower dual ready_ns ratio
is <= 0.90 in all four restarts; Inconclusive unless the shared 0 cell is eligible and the
49152 cell passes the skew rule in all four (the reservation may move its ptx solo, which is
reported as the solo penalty). The reservation is not partitioning, and the occupancy it
produces is not observed.
"""
import atexit
import functools
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pressure_run", HERE / "run.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
A, R = P.A, P.R

PROCESSES = ["pilot"] + ["restart%d" % r for r in range(P.RESTARTS)]
SIDES = ("gfx", "ptx")
DUALS = ("dual_gp", "dual_pg")
SERIALS = ("gp", "pg")
GFX_SEED_XOR = 0x80000000
M32 = 0xffffffff
SOLO_BAND_NS = (2400000, 3600000)
SHA256 = re.compile(r"[0-9a-f]{64}")
CLOCK_FIELDS = len(R.SMI[1].split(","))
# the collection driver must have hashed these; the operator reconciles the values
HASHES = P.REQUIRED + tuple("build.sh common.hpp graphics.cpp host.cpp oracle.hpp ptx.cpp run.py "
                            "../queue/analyze.py ../queue/run.py ../domain/wide.cu".split())
BACKEND = ("host: backend=embedded launch=VK_NV_cuda_kernel_launch module=wide.ptx "
           "function=chain output=host_coherent wait=fence")
CHOSEN = re.compile(r"host: chosen gfx_family=(\d+) gfx_index=0 ptx_family=(\d+) ptx_index=0 "
                    r"priority=1\.0")

COMPRESSION = "Candidate compression"
NOT_MET = "Criterion not met"
MIXED = "Mixed"
INCONCLUSIVE = "Inconclusive"
IMPROVEMENT = "Material improvement"
BENEFIT = "Material benefit"
NOT_MATERIAL = "Not material"


# --- collection checks -----------------------------------------------------------------

def check_clock_snapshot(snapshot):
    """A successful, complete R.clocks() record of a GPU with MIG mode Disabled."""
    lines = snapshot["output"].splitlines()
    values = [v.strip() for v in lines[-1].split(",")] if len(lines) == 2 else []
    if (snapshot["exit"] != 0 or len(values) != CLOCK_FIELDS or not all(values)
            or values[-1] != "Disabled"):
        raise ValueError("incomplete clock snapshot")


def check_log(log):
    """Gates the host must have logged to stderr."""
    for line in ("host: uuid_match=1", BACKEND, "host: wrong_seed_rejected side=gfx",
                 "host: wrong_seed_rejected side=ptx"):
        if log.count(line) != 1:
            raise ValueError("log lacks %r" % line)
    if any(line.startswith(("host: wrong_seed_accepted", "host: output mismatch",
                            "host: bad input line")) for line in log):
        raise ValueError("log reports a failure")
    chosen = [CHOSEN.fullmatch(line) for line in log if line.startswith("host: chosen ")]
    if len(chosen) != 1 or not chosen[0] or chosen[0][1] == chosen[0][2]:
        raise ValueError("ptx did not run on queue 0 of a separate queue family")


def check_provenance(provenance, study):
    hashes = provenance["sha256"]
    missing = [name for name in HASHES if name not in hashes]
    if missing:
        raise ValueError("hash missing: %s" % ", ".join(missing))
    if not all(isinstance(v, str) and SHA256.fullmatch(v) for v in hashes.values()):
        raise ValueError("malformed hash")
    want = {"master_seed": A.MASTER_SEED, "restarts": P.RESTARTS, "blocks": P.BLOCKS,
            "warmup_blocks": P.WARMUP_BLOCKS, "conditioning_rows": P.CONDITIONING_ROWS,
            "calibration_rows": P.CALIBRATION_ROWS,
            "calibration_discard": P.CALIBRATION_DISCARD, "target_ns": P.TARGET_NS,
            "round_limits": P.ROUND_LIMITS, "cells": P.cells(study)}
    if provenance["protocol"] != json.loads(json.dumps(want)):
        raise ValueError("recorded protocol differs from the study protocol")


def read_rows(path):
    lines = path.read_text().splitlines()
    if not lines or lines[0] != P.HEADER:
        raise ValueError("bad or missing header")
    return [P.parse_row(line) for line in lines[1:]]


def check_rows(rows, requests):
    if len(rows) != len(requests):
        raise ValueError("%d rows, expected %d" % (len(rows), len(requests)))
    for row, request in zip(rows, requests):
        P.check_row(row, request)
        if max(row["words"]) > M32:
            raise ValueError("word outside uint32 in block %d %s" % request[:2])


def load(outdir, reasons, anomalies):
    """(study, locked, {process: rows}, restarts whose rows match the schedule); appends
    every global failure to reasons."""

    def guarded(name, fn):
        try:
            return fn()
        except OSError as err:  # the message can quote a private path
            reasons.append("%s: %s" % (name, type(err).__name__))
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as err:
            reasons.append("%s: %s" % (name, err))
        return None

    def read_json(name):
        def parse():
            data = json.loads((outdir / name).read_text())
            if not isinstance(data, dict):  # a bare null would otherwise skip its checks
                raise ValueError("not a JSON object")
            return data

        return guarded(name, parse)

    provenance = read_json("provenance.json")
    status = read_json("status.json")
    study = guarded("provenance.json", lambda: provenance["study"])
    if study not in P.STUDIES:
        reasons.append("unknown study")
        return None, None, {}, []
    guarded("provenance.json", lambda: check_provenance(provenance, study))
    records = {}

    def check_status():
        records.update((p["name"], p) for p in status["processes"])
        if status["study"] != study:
            raise ValueError("study differs from provenance")
        if status["complete"] is not True or status["error"] is not None:
            raise ValueError("run incomplete: %s" % status["error"])
        if [p["name"] for p in status["processes"]] != PROCESSES:
            raise ValueError("processes missing or out of order")

    guarded("status.json", check_status)

    def check_process(name):
        record = records[name]
        if record["exit"] != 0:
            raise ValueError("host exit status %s" % record["exit"])
        if record["argv"] != [R.HOST]:
            raise ValueError("wrong host command")
        for end in ("clocks_before", "clocks_after"):
            check_clock_snapshot(record[end])
        for suffix in ("csv", "stderr"):
            data = (outdir / (name + "." + suffix)).read_bytes()
            if hashlib.sha256(data).hexdigest() != record[suffix + "_sha256"]:
                raise ValueError("%s changed since it was collected" % suffix)
        log = data.decode().splitlines()  # stderr
        check_log(log)
        other = sum(not line.startswith("host: ") for line in log)
        if other:
            anomalies.append("%s: %d stderr lines not from the host" % (name, other))

    rows_of = {}
    for name in PROCESSES:
        guarded(name, lambda: check_process(name))
        rows = guarded(name + ".csv", lambda: read_rows(outdir / (name + ".csv")))
        if rows is not None:
            rows_of[name] = rows
            guarded(name, lambda: _check_count(records[name], rows))

    def lock_from_pilot():
        calibration = P.calibration(study)
        requests = P.conditioning(P.RESTARTS) + [q for _, _, qs in calibration for q in qs]
        rows = rows_of["pilot"]
        check_rows(rows, requests)
        locked, at = {"gfx": {}, "ptx": {}}, P.CONDITIONING_ROWS
        for side, level, _ in calibration:
            initial = (P.INITIAL_GFX if side == "gfx" else P.INITIAL_PTX)[level]
            elapsed = [r["elapsed_ns"] for r in rows[at:at + P.CALIBRATION_ROWS]]
            locked[side][level] = P.lock_rounds(initial, elapsed)
            at += P.CALIBRATION_ROWS
        return locked

    locked = guarded("pilot.csv", lock_from_pilot) if "pilot" in rows_of else None
    lock = read_json("lock.json")

    def check_lock():
        for side in SIDES:
            if lock[side + "_rounds"] != {str(k): v for k, v in locked[side].items()}:
                raise ValueError("locked %s rounds differ from the pilot calibration" % side)
        if lock["sha256"] != provenance["sha256"]:
            raise ValueError("binary/source hashes differ from provenance")

    scheduled = []
    if locked is not None:
        if lock is not None:
            guarded("lock.json", check_lock)
        for r in range(P.RESTARTS):
            name = "restart%d" % r
            if name not in rows_of:
                continue
            before = len(reasons)
            guarded(name, lambda: check_rows(
                rows_of[name], P.conditioning(r) + P.schedule(study, r, locked)))
            if len(reasons) == before:
                scheduled.append(r)
    return study, locked, rows_of, scheduled


def _check_count(record, rows):
    if record["rows"] != len(rows):
        raise ValueError("%d rows in the file, %s recorded" % (len(rows), record["rows"]))


# --- exact outputs ---------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _replay_binary():
    build = tempfile.mkdtemp(prefix="e09-replay-")
    atexit.register(shutil.rmtree, build, True)
    binary = os.path.join(build, "replay")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-march=native",
                    str(HERE / "replay.cpp"), "-o", binary], check=True)
    return binary


def verify(requests):
    """[bool] for replay.cpp request lines."""
    done = subprocess.run([_replay_binary()], input="".join(r + "\n" for r in requests),
                          stdout=subprocess.PIPE, universal_newlines=True, check=True)
    flags = done.stdout.split()
    if len(flags) != len(requests):
        raise ValueError("replay answered %d of %d requests" % (len(flags), len(requests)))
    return [f == "1" for f in flags]


def check_outputs(rows_of):
    """Reasons for any retained word that differs from the replay."""
    where = {}  # (side, rounds, seed, width, words) -> first use; cells share seeds
    for name, rows in rows_of.items():
        for row in rows:
            at = 0
            for i, (side, lanes) in enumerate(zip(SIDES, A.CHECKED.get(row["arm"], (0, 0)))):
                if not lanes:
                    continue
                words = tuple(row["words"][at:at + P.WORDS])
                at += P.WORDS
                rounds, width = row[side + "_rounds"], row["width"] if side == "gfx" else 1
                seed = row["seed"] ^ GFX_SEED_XOR if side == "gfx" else row["seed"]
                # malformed values already failed the schedule; do not spend time on them
                if (len(words) == P.WORDS and rounds <= P.ROUND_LIMITS[1] and seed <= M32
                        and 0 < width <= 256 and max(words) <= M32):
                    where.setdefault((i, rounds, seed, width, words), (name, row, side))
    keys = list(where)
    lines = ["%d %d %d %d %s" % (k[:4] + (" ".join(map(str, k[4])),)) for k in keys]
    bad = [where[k] for k, ok in zip(keys, verify(lines)) if not ok]
    if not bad:
        return []
    name, row, side = bad[0]
    return ["%d output vectors differ from the replay, first: %s block %d %s side %s"
            % (len(bad), name, row["block"], row["arm"], side)]


# --- timing ----------------------------------------------------------------------------

def measured_rows(rows):
    """{cell: rows of the measured blocks}; conditioning and warm-up rows are dropped."""
    found = {}
    for row in rows:
        reference = P.REFERENCE_LABEL <= row["block"] < P.CONDITIONING_LABEL
        block = row["block"] - P.REFERENCE_LABEL * reference
        if P.WARMUP_BLOCKS <= block < P.BLOCKS:
            cell = (row["width"], row["blocks"], row["path"], row["shared"], reference)
            found.setdefault(cell, []).append(row)
    return found


def ratios(med):
    """(slower dual, faster serial, solo sum)."""
    return (max(med[a] for a in DUALS), min(med[a] for a in SERIALS),
            med["gfx"] + med["ptx"])


def cell_restart(rows, restart):
    """Medians, C, Q, eligibility and compression of one cell in one restart."""
    med, ready = ({arm: median(r[column] for r in rows if r["arm"] == arm) for arm in A.ARMS}
                  for column in ("elapsed_ns", "ready_ns"))
    slow, fast, total = ratios(med)
    ready_slow, ready_fast, ready_total = ratios(ready)
    shorter = min(med[s] for s in SIDES)
    skew_ok = {a: sum(10 * r["skew_ns"] < shorter for r in rows if r["arm"] == a) for a in DUALS}
    ineligible = ["%s solo outside 2.4-3.6 ms" % s for s in SIDES
                  if not SOLO_BAND_NS[0] <= med[s] <= SOLO_BAND_NS[1]]
    # medians of integers are multiples of 0.5, so these comparisons are exact
    if 4 * max(med[s] for s in SIDES) > 5 * shorter:
        ineligible.append("solo ratio above 1.25")
    skew_valid = all(n >= 5 for n in skew_ok.values())
    if not skew_valid:
        ineligible.append("dual skew")
    return {"restart": restart, "medians_ns": med, "ready_medians_ns": ready,
            "C": slow / fast, "Q": slow / total,
            "ready_C": ready_slow / ready_fast, "ready_Q": ready_slow / ready_total,
            "skew_ok_rows": skew_ok, "skew_valid": skew_valid,
            "eligible": not ineligible, "ineligible": ineligible,
            "compressed": 5 * slow <= 4 * fast and 5 * slow <= 4 * total}


def every_restart(entries, key):
    return len(entries) == P.RESTARTS and all(e[key] for e in entries)


def cell_verdict(restarts, valid):
    if not (valid and every_restart(restarts, "eligible")):
        return INCONCLUSIVE
    passed = sum(r["compressed"] for r in restarts)
    return COMPRESSION if passed == P.RESTARTS else NOT_MET if passed == 0 else MIXED


def slower_dual(restart, column="medians_ns"):
    return max(restart[column][a] for a in DUALS)


def material(pairs, column, usable, yes):
    """Verdict on slower dual(changed) / slower dual(base) <= 0.90 in every restart."""
    if not usable or len(pairs) != P.RESTARTS:
        return INCONCLUSIVE
    return yes if all(10 * slower_dual(new, column) <= 9 * slower_dual(base, column)
                      for base, new in pairs) else NOT_MATERIAL


def paired(timing, base, changed):
    """[(base restart, changed restart)] of the restarts both cells have."""
    by_restart = {r["restart"]: r for r in timing.get(base, ())}
    return [(by_restart[r["restart"]], r) for r in timing.get(changed, ())
            if r["restart"] in by_restart]


def compare_paths(study, timing, valid):
    found = []
    for width, blocks, path, shared, reference in P.cells(study):
        if reference or path == "inline":
            continue
        pairs = paired(timing, (width, blocks, "inline", shared, False),
                       (width, blocks, path, shared, False))
        usable = valid and all(base["eligible"] and new["eligible"] for base, new in pairs)
        found.append({
            "width": width, "blocks": blocks, "path": path,
            "restarts": [{"restart": new["restart"],
                          "elapsed_ratio": slower_dual(new) / slower_dual(base),
                          "ready_ratio": slower_dual(new, "ready_medians_ns")
                          / slower_dual(base, "ready_medians_ns")} for base, new in pairs],
            "elapsed": material(pairs, "medians_ns", usable, IMPROVEMENT),
            "ready": material(pairs, "ready_medians_ns", usable, IMPROVEMENT)})
    return found


def compare_reservation(study, timing, valid):
    base_shared, capped_shared = P.STUDIES[study]["shared"]
    found = []
    for width, blocks, path, shared, _ in P.cells(study):
        if shared != base_shared:
            continue
        pairs = paired(timing, (width, blocks, path, base_shared, False),
                       (width, blocks, path, capped_shared, False))
        usable = valid and all(base["eligible"] and new["skew_valid"] for base, new in pairs)
        found.append({
            "width": width, "blocks": blocks, "shared": capped_shared,
            "restarts": [{"restart": new["restart"],
                          "ready_ratio": slower_dual(new, "ready_medians_ns")
                          / slower_dual(base, "ready_medians_ns"),
                          "ptx_solo_penalty": new["medians_ns"]["ptx"] / base["medians_ns"]["ptx"]}
                         for base, new in pairs],
            "verdict": material(pairs, "ready_medians_ns", usable, BENEFIT)})
    return found


def analyze(outdir):
    reasons, anomalies = [], []
    study, locked, rows_of, scheduled = load(Path(outdir), reasons, anomalies)
    reasons += check_outputs(rows_of)
    valid = not reasons
    result = {"study": study, "verdict": "Reported per cell" if valid else INCONCLUSIVE,
              "reasons": reasons, "anomalies": anomalies, "locked": locked}
    if study is None:
        return result
    timing = {}
    for r in scheduled:
        for cell, rows in measured_rows(rows_of["restart%d" % r]).items():
            timing.setdefault(cell, []).append(cell_restart(rows, r))
    result["cells"], result["references"] = [], []
    for cell in P.cells(study):
        width, blocks, path, shared, reference = cell
        entry = {"width": width, "blocks": blocks, "path": path, "shared": shared,
                 "restarts": timing.get(cell, [])}
        if not reference:
            entry["verdict"] = cell_verdict(entry["restarts"], valid)
        result["references" if reference else "cells"].append(entry)
    if len(P.STUDIES[study]["shared"]) > 1:
        result["reservation"] = compare_reservation(study, timing, valid)
    else:
        result["paths"] = compare_paths(study, timing, valid)
    return result


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("usage: python3 -B analyze.py OUTDIR")
    result = analyze(sys.argv[1])
    text = json.dumps(result, indent=1)
    (Path(sys.argv[1]) / "summary.json").write_text(text + "\n")
    print(json.dumps({k: result[k] for k in ("study", "verdict", "reasons", "anomalies")}, indent=1))


if __name__ == "__main__":
    main()
