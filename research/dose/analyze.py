#!/usr/bin/env python3
"""E10 analysis. Usage: python3 -B analyze.py OUTDIR      one job; writes OUTDIR/summary.json
                     python3 -B analyze.py OUTA OUTB   both jobs; prints the combined result

Global validity: all four restarts complete, host gates in every log, identical GPU name and
driver in every clock snapshot, file hashes, schedule.json equal to run.py's schedule for the
job, every request logged in order with monotonic times, row shape, and every retained word
replayed on the CPU (../pressure/replay.cpp).

Ratios are within-pair ready_ns treatment/control (dose 0) of the measured cycles; medians
are exact (no rounding) and no row is dropped. Per restart:
  primary     max over the two dual orders of the median of 8 ratios, contrast 49152
  placebo     median gfx ratio, contrast 49152, within [0.90, 1.10]
  order       per dual order, |median(treatment-first) - median(control-first)| <= 0.10
  skew        per dual order and dose of contrast 49152, >= 7 of 8 rows with 10*skew_ns below
              the smaller of the gfx and ptx solo median elapsed_ns of that contrast and dose
  dual_specific  primary <= min(median ratio of gp, pg, ptx) - 0.05

Verdict: Inconclusive if global validity, placebo, order or skew fails in any restart;
otherwise Material (primary <= 0.90 in all restarts), Not material (in none) or Mixed. The
job's dual_specific is reported only for Material, and applies only if both jobs are.

The probe is judged separately and never changes the verdict: supported if in every launch the
median over SMs of the maximal number of resident blocks is >= 5 at dose 0 and <= 3 at dose
49152; unsupported if valid and a depth criterion is missed; inconclusive if missing,
invalid, a block changed SM or a launch was observed on fewer than 90 SMs. It is a proxy,
not an occupancy proof.

Combined: OUTA and OUTB are analyzed afresh and must be jobs A and B, with identical timing
file hashes (every hashed file that is not probe-only) and one GPU name and driver;
otherwise, or if either job is Inconclusive, the verdict is Inconclusive. Else it is the
label both share, or Mixed. dual_specific is reported only for a combined Material and needs
every restart of both jobs. The probe is supported only if supported in both; it is
inconclusive if either is, if the jobs are not comparable, or if a probe-only file hash
(PROBE_HASHES, probe.*) is missing or differs. A probe-only hash never affects the timing
verdict.
"""
import hashlib
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = _module("dose_run", HERE / "run.py")
S = _module("pressure_analyze", HERE.parent / "pressure" / "analyze.py")
P = D.P

PROCESSES = ["restart%d" % r for r in range(D.RESTARTS)]
DUALS = S.DUALS
ORDERS = ("treatment_first", "control_first")
HALVES = {"early": range(D.WARMUP_CYCLES, 6), "late": range(6, D.CYCLES)}
HASHES = D.REQUIRED + tuple(
    "build.sh run.py host.patch host.gen.cpp ../pressure/host.cpp ../pressure/graphics.cpp "
    "../pressure/ptx.cpp ../pressure/common.hpp ../pressure/oracle.hpp ../pressure/run.py "
    "../queue/analyze.py ../queue/run.py ../domain/run.py ../domain/wide.cu".split())
PROBE_HASHES = ("probe", "probe.ptx", "probe.cu", "probe.hpp", "probe_ptx.gen.cpp")
BLOCKS_HEADER = "trial,block,bytes,sm0,sm1,t0,t1"
SHARED_LIMIT = "host: cuda_shared_per_block=%d" % D.PRIMARY

MATERIAL_RATIO = Fraction(9, 10)
PLACEBO_BAND = (Fraction(9, 10), Fraction(11, 10))
ORDER_LIMIT = Fraction(1, 10)
SPECIFIC_MARGIN = Fraction(1, 20)
SKEW_PASSES = 7
MIN_SMS = 90
CONTROL_DEPTH = 5
DOSED_DEPTH = 3

MATERIAL, NOT_MATERIAL, MIXED, INCONCLUSIVE = "Material", "Not material", "Mixed", "Inconclusive"
SUPPORTED, UNSUPPORTED, UNKNOWN = "supported", "unsupported", "inconclusive"


# --- collection checks -----------------------------------------------------------------

def _guarded(reasons, name, fn):
    try:
        return fn()
    except OSError as err:  # the message can quote a private path
        reasons.append("%s: %s" % (name, type(err).__name__))
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as err:
        reasons.append("%s: %s" % (name, err))
    return None


def _read_json(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def check_log(log, module, sides=S.SIDES):
    """Gates the host must have logged to stderr. sides are those the process ran: each
    logs its wrong-seed rejection when it first runs."""
    backend = S.BACKEND.replace("wide.ptx", module)
    for line in ("host: uuid_match=1", backend, SHARED_LIMIT) + tuple(
            "host: wrong_seed_rejected side=%s" % side for side in sides):
        if log.count(line) != 1:
            raise ValueError("log lacks %r" % line)
    if any(line.startswith(("host: wrong_seed_accepted", "host: output mismatch",
                            "host: bad input line")) for line in log):
        raise ValueError("log reports a failure")
    chosen = [S.CHOSEN.fullmatch(line) for line in log if line.startswith("host: chosen ")]
    if len(chosen) != 1 or not chosen[0] or chosen[0][1] == chosen[0][2]:
        raise ValueError("ptx did not run on queue 0 of a separate queue family")


def check_hashes(hashes, names):
    missing = [name for name in names if name not in hashes]
    if missing:
        raise ValueError("hash missing: %s" % ", ".join(missing))
    if not all(isinstance(hashes[n], str) and S.SHA256.fullmatch(hashes[n]) for n in names):
        raise ValueError("malformed hash")


def gpu_identity(record):
    """{(name, driver_version)} of the process's two clock snapshots."""
    found = set()
    for end in ("clocks_before", "clocks_after"):
        S.check_clock_snapshot(record[end])
        values = record[end]["output"].splitlines()[1].split(",")
        found.add((values[1].strip(), values[2].strip()))
    return found


def check_times(path, schedule):
    """The request log follows the schedule and its monotonic times never go back."""
    lines = path.read_text().splitlines()
    if not lines or lines[0] != D.LOG_HEADER or len(lines) != len(schedule) + 1:
        raise ValueError("request log incomplete")
    last = 0
    for line, row in zip(lines[1:], schedule):
        fields = line.split(",")
        want = ["" if row[n] is None else str(row[n]) for n in D.LOG_FIELDS]
        if fields[:-2] != want:
            raise ValueError("request log departs from the schedule at index %d" % row["index"])
        sent, received = int(fields[-2]), int(fields[-1])
        if not last <= sent <= received:
            raise ValueError("request times not monotonic at index %d" % row["index"])
        last = received


def read_process(outdir, record, name, schedule, binary, module, extra=()):
    """Checked CSV rows of one process."""
    if record["exit"] != 0:
        raise ValueError("host exit status %s" % record["exit"])
    if record["argv"] != [binary]:
        raise ValueError("wrong host command")
    for suffix in ("csv", "stderr", "log.csv") + extra:
        data = (outdir / (name + "." + suffix)).read_bytes()
        if hashlib.sha256(data).hexdigest() != record[suffix + "_sha256"]:
            raise ValueError("%s changed since it was collected" % suffix)
    ran = [any(S.P.A.CHECKED[row["arm"]][i] for row in schedule) for i in range(len(S.SIDES))]
    check_log((outdir / (name + ".stderr")).read_text().splitlines(), module,
              [side for side, used in zip(S.SIDES, ran) if used])
    check_times(outdir / (name + ".log.csv"), schedule)
    rows = S.read_rows(outdir / (name + ".csv"))
    S.check_rows(rows, [D.request(row) for row in schedule])
    if record["rows"] != len(rows):
        raise ValueError("%d rows in the file, %s recorded" % (len(rows), record["rows"]))
    return rows


def load(outdir, reasons, anomalies):
    """(job, plan, provenance, status, {restart: rows}, {(gpu, driver)}); appends global
    failures."""
    provenance = _guarded(reasons, "provenance.json",
                          lambda: _read_json(outdir / "provenance.json"))
    status = _guarded(reasons, "status.json", lambda: _read_json(outdir / "status.json"))
    job = _guarded(reasons, "provenance.json", lambda: provenance["job"])
    if job not in D.JOBS:
        reasons.append("unknown job")
        return None, None, provenance, status, {}, set()
    plan = json.loads(json.dumps(D.schedule(job)))

    def check_provenance():
        check_hashes(provenance["sha256"], HASHES)
        if (provenance["study"], provenance["job_index"]) != ("e10", D.JOBS[job]):
            raise ValueError("wrong study or job index")
        data = (outdir / "schedule.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != provenance["schedule_sha256"]:
            raise ValueError("schedule.json changed since it was collected")
        if json.loads(data) != plan:
            raise ValueError("schedule differs from the study schedule")

    _guarded(reasons, "provenance.json", check_provenance)
    records = {}

    def check_status():
        records.update((p["name"], p) for p in status["processes"])
        if (status["study"], status["job"]) != ("e10", job):
            raise ValueError("study or job differs from provenance")
        if status["complete"] is not True:
            raise ValueError("run incomplete: %s" % status["error"])
        if [p["name"] for p in status["processes"]][:D.RESTARTS] != PROCESSES:
            raise ValueError("processes missing or out of order")
        if status["error"] is not None:
            anomalies.append("error after the restarts completed: %s" % status["error"])

    _guarded(reasons, "status.json", check_status)
    rows_of, identities = {}, set()
    for index, name in enumerate(PROCESSES):
        rows = _guarded(reasons, name, lambda: read_process(
            outdir, records[name], name, plan["restarts"][index]["rows"], D.R.HOST, "wide.ptx"))
        if rows is None:
            continue
        rows_of[index] = rows
        found = _guarded(reasons, name, lambda: gpu_identity(records[name]))
        identities |= found or set()
        other = sum(not line.startswith("host: ")
                    for line in (outdir / (name + ".stderr")).read_text().splitlines())
        if other:
            anomalies.append("%s: %d stderr lines not from the host" % (name, other))
    if len(identities) > 1:
        reasons.append("GPU name or driver differs between snapshots")
    return job, plan, provenance, status, rows_of, identities


# --- timing ----------------------------------------------------------------------------

def pairs_of(schedule, rows):
    """{(contrast, arm): [pair]} of the measured cycles, pair = {cycle, order, control,
    treatment}."""
    found = {}
    for spec, row in zip(schedule, rows):
        if spec["phase"] != "measured":
            continue
        key = (spec["contrast"], spec["arm"], spec["cycle"])
        pair = found.setdefault(key, {"cycle": spec["cycle"], "order": spec["order"]})
        pair["control" if spec["shared"] == D.CONTROL else "treatment"] = row
    grouped = {}
    for (contrast, arm, _), pair in sorted(found.items()):
        grouped.setdefault((contrast, arm), []).append(pair)
    return grouped


def ratio(pairs, column="ready_ns"):
    return median(Fraction(p["treatment"][column], p["control"][column]) for p in pairs)


def times(pairs, column):
    return {side: median(p[side][column] for p in pairs) for side in ("control", "treatment")}


def cell(pairs):
    """Descriptive medians of one (contrast, arm) in one restart."""
    strata = {o: [p for p in pairs if p["order"] == o] for o in ORDERS}
    strata.update((h, [p for p in pairs if p["cycle"] in c]) for h, c in HALVES.items())
    return {"ready_ratio": float(ratio(pairs)), "elapsed_ratio": float(ratio(pairs, "elapsed_ns")),
            "ready_ns": times(pairs, "ready_ns"), "elapsed_ns": times(pairs, "elapsed_ns"),
            "strata": {name: {"pairs": len(found), "ready_ratio": float(ratio(found)),
                              "elapsed_ratio": float(ratio(found, "elapsed_ns"))}
                       for name, found in strata.items()}}


def restart_metrics(restart, grouped):
    primary = {arm: ratio(grouped[D.PRIMARY, arm]) for arm in DUALS}
    worse = max(primary.values())
    others = {arm: ratio(grouped[D.PRIMARY, arm]) for arm in ("gp", "pg", "ptx")}
    placebo = ratio(grouped[D.PRIMARY, "gfx"])
    orders, skew = {}, {}
    for arm in DUALS:
        first, second = (ratio([p for p in grouped[D.PRIMARY, arm] if p["order"] == o])
                         for o in ORDERS)
        orders[arm] = {"treatment_first": first, "control_first": second,
                       "ok": abs(first - second) <= ORDER_LIMIT}
    for side, dose in (("control", D.CONTROL), ("treatment", D.PRIMARY)):
        shorter = min(median(p[side]["elapsed_ns"] for p in grouped[D.PRIMARY, solo])
                      for solo in S.SIDES)
        for arm in DUALS:
            passed = sum(10 * p[side]["skew_ns"] < shorter for p in grouped[D.PRIMARY, arm])
            skew.setdefault(arm, {})[str(dose)] = passed
    failures = []
    if not PLACEBO_BAND[0] <= placebo <= PLACEBO_BAND[1]:
        failures.append("graphics placebo outside [0.90, 1.10]")
    failures += ["%s treatment order effect above 0.10" % a for a in DUALS if not orders[a]["ok"]]
    failures += ["%s dose %s skew passes %d of 8" % (a, dose, n) for a in DUALS
                 for dose, n in skew[a].items() if n < SKEW_PASSES]
    dual_vs_serial = {}
    for side, dose in (("control", D.CONTROL), ("treatment", D.PRIMARY)):
        ready = {arm: times(grouped[D.PRIMARY, arm], "ready_ns")[side]
                 for arm in DUALS + S.SERIALS}
        dual_vs_serial[str(dose)] = (max(ready[a] for a in DUALS)
                                     / min(ready[a] for a in S.SERIALS))
    return {"restart": restart,
            "primary": float(worse),
            "primary_by_order": {a: float(v) for a, v in primary.items()},
            "material": worse <= MATERIAL_RATIO,
            "comparators": {a: float(v) for a, v in others.items()},
            "dual_specific": worse <= min(others.values()) - SPECIFIC_MARGIN,
            "placebo": float(placebo),
            "order_effect": {a: {o: float(v[o]) for o in ORDERS} for a, v in orders.items()},
            "skew_passes": skew,
            "dual_over_faster_serial_ready": dual_vs_serial,
            "failures": failures}


def verdict(restarts, valid):
    if not valid or len(restarts) != D.RESTARTS or any(r["failures"] for r in restarts):
        return INCONCLUSIVE
    passed = sum(r["material"] for r in restarts)
    return MATERIAL if passed == D.RESTARTS else NOT_MATERIAL if passed == 0 else MIXED


# --- probe -----------------------------------------------------------------------------

def max_depth(intervals):
    """Maximal overlap of half-open [t0, t1): an end at t precedes a start at t."""
    depth = best = 0
    for _, step in sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals]):
        depth += step
        best = max(best, depth)
    return best


def read_blocks(path, schedule):
    """[{sm: [(t0, t1)]}] per trial, after exact coverage, bytes and timing checks."""
    lines = path.read_text().splitlines()
    if not lines or lines[0] != BLOCKS_HEADER:
        raise ValueError("bad or missing block header")
    launches = [{} for _ in schedule]
    seen = set()
    for line in lines[1:]:
        trial, block, size, sm0, sm1, t0, t1 = (P.A._uint(f) for f in line.split(","))
        if trial >= len(schedule) or block >= D.BLOCKS or (trial, block) in seen:
            raise ValueError("unexpected or repeated block record")
        seen.add((trial, block))
        if size != schedule[trial]["shared"]:
            raise ValueError("trial %d allocated %d bytes, requested %d"
                             % (trial, size, schedule[trial]["shared"]))
        if sm0 != sm1:
            raise ValueError("trial %d block %d changed SM" % (trial, block))
        if t1 <= t0:
            raise ValueError("trial %d block %d has an empty interval" % (trial, block))
        launches[trial].setdefault(sm0, []).append((t0, t1))
    if len(seen) != len(schedule) * D.BLOCKS:
        raise ValueError("%d block records, expected %d" % (len(seen), len(schedule) * D.BLOCKS))
    return launches


def probe(outdir, plan, provenance, status):
    reasons = []

    def collect():
        if status["probe"]["complete"] is not True:
            raise ValueError("probe incomplete: %s" % status["probe"]["error"])
        check_hashes(provenance["sha256"], PROBE_HASHES)
        record, = [p for p in status["processes"] if p["name"] == "probe"]
        schedule = plan["probe"]["rows"]
        rows = read_process(outdir, record, "probe", schedule, "./probe", "probe.ptx",
                            ("blocks.csv",))
        gpu_identity(record)
        wrong = S.check_outputs({"probe": rows})
        if wrong:
            raise ValueError(wrong[0])
        return schedule, read_blocks(outdir / "probe.blocks.csv", schedule)

    found = _guarded(reasons, "probe", collect)
    if found is None:
        return {"status": UNKNOWN, "reasons": reasons, "launches": []}
    launches, met, covered = [], True, True
    for spec, by_sm in zip(*found):
        depth = median(max_depth(v) for v in by_sm.values())
        dose = spec["shared"]
        launches.append({"cycle": spec["cycle"], "dose": dose, "sms": len(by_sm),
                         "median_max_depth": depth})
        covered &= len(by_sm) >= MIN_SMS
        met &= ((dose != D.CONTROL or depth >= CONTROL_DEPTH)
                and (dose != D.PRIMARY or depth <= DOSED_DEPTH))
    if not covered:
        reasons.append("a launch was observed on fewer than %d SMs" % MIN_SMS)
    return {"status": UNKNOWN if not covered else SUPPORTED if met else UNSUPPORTED,
            "reasons": reasons, "launches": launches}


# --- result ----------------------------------------------------------------------------

def analyze(outdir):
    outdir = Path(outdir)
    reasons, anomalies = [], []
    job, plan, provenance, status, rows_of, identities = load(outdir, reasons, anomalies)
    reasons += S.check_outputs({PROCESSES[r]: rows for r, rows in rows_of.items()})
    restarts, cells = [], []
    for index, rows in rows_of.items():
        grouped = pairs_of(plan["restarts"][index]["rows"], rows)
        restarts.append(restart_metrics(index, grouped))
        cells += [dict(restart=index, contrast=contrast, arm=arm, **cell(pairs))
                  for (contrast, arm), pairs in sorted(grouped.items())]
    outcome = verdict(restarts, not reasons)
    specific = all(r["dual_specific"] for r in restarts) if outcome == MATERIAL else None
    hashes = provenance.get("sha256") if provenance is not None else None
    return {"study": "e10", "job": job, "verdict": outcome, "dual_specific": specific,
            "identity": {"sha256": hashes, "gpu": sorted(map(list, identities))},
            "reasons": reasons, "anomalies": anomalies, "restarts": restarts, "cells": cells,
            "probe": (probe(outdir, plan, provenance, status) if plan is not None else
                      {"status": UNKNOWN, "reasons": ["unknown job"], "launches": []})}


def combine(a, b):
    """The registered A/B result from the two jobs' analyze() results."""
    reasons = []
    if (a["job"], b["job"]) != ("A", "B"):
        reasons.append("expected jobs A and B, got %s and %s" % (a["job"], b["job"]))
    first, second = a["identity"], b["identity"]

    x, y = first["sha256"] or {}, second["sha256"] or {}

    def probe_only(name):
        return name in PROBE_HASHES or name.startswith("probe.")

    def differing(names):
        """Names that either job lacks or that the jobs disagree on."""
        return sorted(n for n in names if x.get(n) is None or x.get(n) != y.get(n))

    hashed = set(x) | set(y)
    timing = differing(set(HASHES) | {n for n in hashed if not probe_only(n)})
    diagnostic = differing(set(PROBE_HASHES) | set(filter(probe_only, hashed)))
    if timing:
        reasons.append("timing file hashes missing or different: %s" % ", ".join(timing))
    probe_reasons = (["diagnostic file hashes missing or different: %s" % ", ".join(diagnostic)]
                     if diagnostic else [])
    if len(first["gpu"]) != 1 or first["gpu"] != second["gpu"]:
        reasons.append("GPU name or driver differs between the jobs")
    verdicts = [a["verdict"], b["verdict"]]
    if reasons or INCONCLUSIVE in verdicts:
        outcome = INCONCLUSIVE
    else:
        outcome = verdicts[0] if verdicts[0] == verdicts[1] else MIXED
    probes = [a["probe"]["status"], b["probe"]["status"]]
    if reasons or probe_reasons or UNKNOWN in probes:
        proxy = UNKNOWN
    else:
        proxy = SUPPORTED if probes == [SUPPORTED] * 2 else UNSUPPORTED
    return {"study": "e10", "verdict": outcome,
            "dual_specific": (a["dual_specific"] and b["dual_specific"]
                              if outcome == MATERIAL else None),
            "probe": proxy, "reasons": reasons, "probe_reasons": probe_reasons,
            "jobs": [{"job": j["job"], "verdict": j["verdict"],
                      "dual_specific": j["dual_specific"], "probe": j["probe"]["status"],
                      "reasons": j["reasons"]} for j in (a, b)]}


def main():
    if len(sys.argv) not in (2, 3) or not all(Path(p).is_dir() for p in sys.argv[1:]):
        sys.exit("usage: python3 -B analyze.py OUTDIR | OUTA OUTB")
    if len(sys.argv) == 3:
        print(json.dumps(combine(*map(analyze, sys.argv[1:])), indent=1))
        return
    result = analyze(sys.argv[1])
    (Path(sys.argv[1]) / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    brief = {k: result[k] for k in ("job", "verdict", "dual_specific", "reasons", "anomalies")}
    brief["validity_failures"] = {r["restart"]: r["failures"] for r in result["restarts"]
                                  if r["failures"]}
    brief["probe"] = {k: result["probe"][k] for k in ("status", "reasons")}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
