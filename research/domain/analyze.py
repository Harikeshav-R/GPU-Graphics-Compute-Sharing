#!/usr/bin/env python3
"""E06, E06b, E07 and E08 analysis. Usage: python3 analyze.py OUTDIR   (writes OUTDIR/summary.json)

Global validity (complete schedule, files and hashes, logged gates, device identity, exact
outputs, row timing): any failure makes the whole study Inconclusive and nothing else is
reported. Otherwise results are per condition (mode-route), per restart, never pooled across
restarts, with no excluded rows beyond the two warm-up blocks.
"""
import atexit
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

import run as D

A = D.A
SIDES = ("gfx", "ptx")
DUALS = ("dual_gp", "dual_pg")
SERIALS = ("gp", "pg")
GFX_SEED_XOR = 0x80000000
CLOCK_RECORDS = 257
BIN_NS = 1000000
E06B_BIN_NS = 2000000
SLACK_NS = 2000
RATE_MARGIN = 1.05  # R = margin * max solo ticks per host ns: assumed, not a proven maximum
SENSITIVITY_MARGIN = 1.10  # reported, never used for a verdict
MIN_FULL_BINS = 30
SHA256 = re.compile(r"[0-9a-f]{64}")
M32 = 0xffffffff
# sources the collection driver must have hashed; the operator reconciles the values
SOURCES = tuple("host.cpp graphics.cpp ptx.cpp common.hpp native.hpp oracle.hpp clock.cu wide.cu "
                "clock.frag wide.frag run.py analyze.py replay.cpp build.sh job.sh "
                "../queue/run.py ../queue/analyze.py ../queue/kernel.cu ../queue/chain.frag "
                "../queue/quad.vert".split())
CLOCK_FIELDS = len(D.R.SMI[1].split(","))
MODULE = {"base": "base", "clock": "clock", "wide": "wide", "heavy": "wide"}

COMPRESSION = "Candidate compression"
NOT_MET = "Criterion not met"
MIXED = "Mixed"
INCONCLUSIVE = "Inconclusive"
JOINT = "Candidate joint progress"
NOT_ESTABLISHED = "Not established"

SCOPE = {
    "e06": "Clock bins rest on an assumed maximum tick rate and on device clocks that may "
           "move; alternation finer than 1 ms, clock motion, rate error and compiler "
           "dependence limit the claim. Non-detection is not evidence of time slicing. "
           "Native results are descriptive.",
    "e06b": "Clock bins of 2 ms rest on an assumed maximum tick rate and on device clocks "
            "that may move; alternation finer than 2 ms, clock motion, rate error and compiler "
            "dependence limit the claim. Non-detection is not evidence of time slicing. No "
            "concurrent base-mode perturbation gate: E06 is the prior evidence on "
            "instrumentation. Interval widths and sample gaps are descriptive.",
    "e07": "Elapsed-time comparison of queue routes. Barrier effects may differ between "
           "routes; no route result by itself shows concurrency.",
    "e08": "Synthetic raster and PTX pressure, not LIBERO. Throughput, or its absence, is not "
           "a concurrency claim. The heavy/wide ratio of ratios is descriptive.",
}


# --- collection checks -----------------------------------------------------------------

def condition_name(mode, route):
    return "%s-%s" % (mode, route)


def check_clock_snapshot(snapshot):
    """A successful, complete R.clocks() record of a GPU with MIG mode Disabled."""
    lines = snapshot["output"].splitlines()
    values = [v.strip() for v in lines[-1].split(",")] if len(lines) == 2 else []
    if (snapshot["exit"] != 0 or len(values) != CLOCK_FIELDS or not all(values)
            or values[-1] != "Disabled"):
        raise ValueError("incomplete clock snapshot")


def check_log(log, mode, route):
    """Gates the host must have logged to stderr."""
    for line in ("host: mode=%s route=%s" % (mode, route), "host: uuid_match=1",
                 "host: wrong_seed_rejected side=gfx", "host: wrong_seed_rejected side=ptx"):
        if log.count(line) != 1:
            raise ValueError("log lacks %r" % line)
    if any("wrong_seed_accepted" in line or "output mismatch" in line for line in log):
        raise ValueError("log reports an output failure")
    if route == "native":
        backend = (r"host: backend=native context=primary stream_flags=0x1 cuda_driver=\d+ "
                   r"module=%s\.ptx function=chain output=mapped_pinned_host wait=poll")
    else:
        backend = (r"host: backend=embedded launch=VK_NV_cuda_kernel_launch module=%s\.ptx "
                   r"function=chain output=host_coherent wait=fence")
    backends = [line for line in log if line.startswith("host: backend=")]
    if len(backends) != 1 or not re.fullmatch(backend % MODULE[mode], backends[0]):
        raise ValueError("log does not show the %s backend" % route)
    chosen = [m for m in (re.fullmatch(
        r"host: chosen gfx_family=(\d+) gfx_index=0 ptx_family=(\d+) ptx_index=(0|1|native) "
        r"priority=1\.0", line) for line in log) if m]
    if len(chosen) != 1:
        raise ValueError("log lacks the queue choice")
    gfx_family, ptx_family, index = chosen[0].groups()
    shares = gfx_family == ptx_family
    wanted = {"compute": (False, "0"), "same": (True, "0"), "second": (True, "1")}
    if (index != "native" if route == "native" else (shares, index) != wanted[route]):
        raise ValueError("queue choice does not match route %s" % route)


def check_brackets(log, rows):
    """E06b clock processes: one 'bracket START_NS END_NS' stderr line per row, in row
    order, on the host steady clock from the first row's start."""
    found = [re.fullmatch(r"bracket (\d+) (\d+)", line)
             for line in log if line.startswith("bracket")]
    if len(found) != len(rows) or not all(found):
        raise ValueError("need one bracket line per row")
    previous = 0
    for i, (match, row) in enumerate(zip(found, rows)):
        start, end = map(int, match.groups())
        if (start != 0 if i == 0 else start < previous):
            raise ValueError("bracket %d is out of order" % i)
        if end - start != row["elapsed_ns"]:
            raise ValueError("bracket %d duration differs from elapsed_ns" % i)
        previous = end


def check_provenance(provenance, study):
    hashes = provenance["sha256"]
    if any(name not in hashes for name in D.REQUIRED):
        raise ValueError("binary, shader or PTX hash missing")
    missing = [name for name in SOURCES if name not in hashes]
    if missing:
        raise ValueError("source hash missing: %s" % ", ".join(missing))
    if not all(isinstance(v, str) and SHA256.fullmatch(v) for v in hashes.values()):
        raise ValueError("malformed source or binary hash")
    want = {"master_seed": A.MASTER_SEED, "restarts": D.RESTARTS, "blocks": D.BLOCKS,
            "warmup_blocks": D.WARMUP_BLOCKS,
            "rounds": {m: D.ROUNDS[m] for m, _ in D.STUDIES[study]},
            "conditions": [list(c) for c in D.STUDIES[study]],
            "order": [D.process_name(*p) for p in D.process_order(study)]}
    if provenance["protocol"] != want:
        raise ValueError("recorded protocol differs from the study protocol")


def load_study(outdir, reasons, anomalies):
    """(study, {(restart, mode, route): rows}); appends every global failure to reasons."""

    def guarded(name, fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
            reasons.append("%s: %s" % (name, err))
            return None

    def load(name):
        return json.loads((outdir / name).read_text())

    provenance = guarded("provenance.json", lambda: load("provenance.json"))
    status = guarded("status.json", lambda: load("status.json"))
    study = guarded("provenance.json", lambda: provenance["study"])
    if study not in D.STUDIES:
        reasons.append("unknown study")
        return None, {}
    guarded("provenance.json", lambda: check_provenance(provenance, study))
    order = D.process_order(study)
    records = {}

    def check_status():
        records.update((p["name"], p) for p in status["processes"])
        if status["study"] != study:
            raise ValueError("study differs from provenance")
        if status["complete"] is not True or status["error"] is not None:
            raise ValueError("run incomplete: %s" % status["error"])
        if [p["name"] for p in status["processes"]] != [D.process_name(*p) for p in order]:
            raise ValueError("processes missing or out of order")

    guarded("status.json", check_status)

    def check_process(name, restart, mode, route):
        record = records[name]
        if (record["mode"], record["route"], record["restart"]) != (mode, route, restart):
            raise ValueError("process record does not match its name")
        if record["exit"] != 0:
            raise ValueError("host exit status %s" % record["exit"])
        if record["argv"] != ["./host", mode, route]:
            raise ValueError("wrong host command")
        for end in ("clocks_before", "clocks_after"):
            check_clock_snapshot(record[end])
        data = {}
        for suffix in ("csv", "stderr"):
            data[suffix] = (outdir / (name + "." + suffix)).read_bytes()
            if hashlib.sha256(data[suffix]).hexdigest() != record[suffix + "_sha256"]:
                raise ValueError("%s changed since it was collected" % suffix)
        log = data["stderr"].decode().splitlines()
        check_log(log, mode, route)
        expected = ("host: ", "bracket ") if study == "e06b" and mode == "clock" else "host: "
        other = sum(not line.startswith(expected) for line in log)
        if other:
            anomalies.append("%s: %d stderr lines not from the host" % (name, other))

    def read_rows(name, restart, mode):
        rows = A._read_rows(outdir / (name + ".csv"))
        wanted = D.schedule(restart)
        if len(rows) != len(wanted) or records[name]["rows"] != len(wanted):
            raise ValueError("%d rows, expected %d" % (len(rows), len(wanted)))
        for row, request in zip(rows, wanted):
            D.check_row(row, mode, *request)
            if max(row["words"]) > M32:
                raise ValueError("word outside uint32 in block %d %s" % request[:2])
            if row["skew_ns"] > row["elapsed_ns"]:
                raise ValueError("skew exceeds elapsed_ns in block %d %s" % request[:2])
        if study == "e06b" and mode == "clock":
            check_brackets((outdir / (name + ".stderr")).read_text().splitlines(), rows)
        return rows

    rows_of = {}
    for restart, mode, route in order:
        name = D.process_name(restart, mode, route)
        guarded(name, lambda: check_process(name, restart, mode, route))
        rows = guarded(name, lambda: read_rows(name, restart, mode))
        if rows is not None:
            rows_of[restart, mode, route] = rows
    return study, rows_of


# --- exact outputs ---------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _replay_binary():
    build = tempfile.mkdtemp(prefix="e06-replay-")
    atexit.register(shutil.rmtree, build, True)
    binary = os.path.join(build, "replay")
    source = Path(__file__).resolve().with_name("replay.cpp")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", str(source), "-o", binary],
                   check=True)
    return binary


def sides_of(row):
    """[(side, emitted words)] of the active sides of a row, gfx first."""
    words, at, out = row["words"], 0, []
    mode_words = D.WORDS[row["mode"]]
    for side, active, count in zip(SIDES, A.CHECKED[row["arm"]], mode_words):
        if active:
            out.append((side, words[at:at + count]))
            at += count
    return out


def side_seed(row, side):
    return row["seed"] ^ GFX_SEED_XOR if side == "gfx" else row["seed"]


def replay_request(row, side, words):
    mode = row["mode"]
    kind = {"base": 0, "wide": 1, "heavy": 1, "clock": 2}[mode]
    lanes = len(words) - (3 * CLOCK_RECORDS if mode == "clock" else 0)
    return "%d %d %d %d %d %s" % (kind, D.ROUNDS[mode], side_seed(row, side), lanes, len(words),
                                  " ".join(map(str, words)))


def verify(requests):
    """[bool] for replay.cpp request lines."""
    done = subprocess.run([_replay_binary()], input="".join(r + "\n" for r in requests),
                          stdout=subprocess.PIPE, universal_newlines=True, check=True)
    flags = done.stdout.split()
    if len(flags) != len(requests):
        raise ValueError("replay answered %d of %d requests" % (len(flags), len(requests)))
    return [f == "1" for f in flags]


def check_outputs(rows_of):
    """Reasons for any emitted word that differs from the replay."""
    where = {}  # request -> first (process, row); conditions share seeds, so dedupe
    for key, rows in rows_of.items():
        for row in rows:
            for side, words in sides_of(row):
                where.setdefault(replay_request(row, side, words), (key, row, side))
    bad = [where[r] for r, ok in zip(where, verify(list(where))) if not ok]
    if not bad:
        return []
    key, row, side = bad[0]
    return ["%d output vectors differ from the replay, first: %s block %d %s side %s"
            % (len(bad), D.process_name(*key), row["block"], row["arm"], side)]


# --- compression -----------------------------------------------------------------------

def restart_timing(rows, restart):
    """Medians, C, Q, compression flag and skew validity of one restart of one condition."""
    measured = [r for r in rows if r["block"] >= D.WARMUP_BLOCKS]
    med = {arm: median(r["elapsed_ns"] for r in measured if r["arm"] == arm) for arm in A.ARMS}
    slow_dual = max(med[a] for a in DUALS)
    fast_serial = min(med[a] for a in SERIALS)
    total = med["gfx"] + med["ptx"]
    shorter = min(med["gfx"], med["ptx"])
    skew_ok = {a: sum(10 * r["skew_ns"] < shorter for r in measured if r["arm"] == a)
               for a in DUALS}
    return {"restart": restart, "medians_ns": med,
            "C": slow_dual / fast_serial, "Q": slow_dual / total,
            # medians of integers are multiples of 0.5, so these comparisons are exact
            "compressed": 5 * slow_dual <= 4 * fast_serial and 5 * slow_dual <= 4 * total,
            "skew_ok_rows": skew_ok,
            "timing_valid": all(n >= 5 for n in skew_ok.values())}


def condition_timing(restarts):
    passed = sum(r["compressed"] for r in restarts)
    if not all(r["timing_valid"] for r in restarts):
        verdict = INCONCLUSIVE
    else:
        verdict = COMPRESSION if passed == len(restarts) else NOT_MET if passed == 0 else MIXED
    return {"verdict": verdict, "compressed_restarts": passed, "restarts": restarts}


def within(a, b, num, den):
    """True if a and b are within a factor num/den of each other."""
    return den * max(a, b) <= num * min(a, b)


def solo_ratios(timing, reference):
    return {s: timing["medians_ns"][s] / reference["medians_ns"][s] for s in SIDES}


def solos_within(timing, reference, num, den):
    return all(within(timing["medians_ns"][s], reference["medians_ns"][s], num, den)
               for s in SIDES)


# --- E06 clock -------------------------------------------------------------------------

def decode_clock(words, lanes):
    """([257 ticks], [256 chunk lengths]) from an exact clock output vector."""
    ticks = [words[i] | words[i + 1] << 32 for i in range(lanes, len(words), 3)]
    lengths = []
    for i in range(CLOCK_RECORDS - 1):
        if i % 2 == 0:
            low, x = words[lanes + 3 * i], words[lanes + 3 * i + 2]
            lengths.append(2048 + ((x ^ low) & 4095))
        else:
            lengths.append(8192 - lengths[-1])
    return ticks, lengths


def pearson(xs, ys):
    """Pearson r; 0.0 if either series is constant."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if not sxx or not syy:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sxx * syy) ** 0.5


def bounds(ticks, rate, elapsed):
    """[(lo, hi)] ns from host submit start for every checkpoint; lo > hi is impossible."""
    first, last = ticks[0], ticks[-1]
    return [(max((t - first) / rate - SLACK_NS, 0), min(elapsed - (last - t) / rate + SLACK_NS,
                                                        elapsed)) for t in ticks]


def progress_bins(spans, full, bin_ns):
    """Full bins holding the whole bounds of two consecutive checkpoints of one side."""
    found = set()
    for (lo, hi), (lo2, hi2) in zip(spans, spans[1:]):
        k = int(lo // bin_ns)
        if k < full and k * bin_ns <= lo2 and hi <= (k + 1) * bin_ns and hi2 <= (k + 1) * bin_ns:
            found.add(k)
    return found


def joint_bins(row, ticks, rates, bin_ns):
    """(joint, full) bins of a two-sided row, or None if any bound is impossible."""
    full = row["elapsed_ns"] // bin_ns
    sets = []
    for side in SIDES:
        spans = bounds(ticks[side], rates[side], row["elapsed_ns"])
        if any(lo > hi for lo, hi in spans):
            return None
        sets.append(progress_bins(spans, full, bin_ns))
    return len(sets[0] & sets[1]), full


def interval_rows(decoded, max_rate):
    """[(arm, side, H ns, max sample gap ns)] of the dual rows at the primary rate. H is the
    width of a checkpoint's time bounds before clipping."""
    out = []
    for row, ticks, _ in decoded:
        if row["arm"] not in DUALS:
            continue
        for side, t in ticks.items():
            rate = RATE_MARGIN * max_rate[side]
            out.append((row["arm"], side,
                        row["elapsed_ns"] - (t[-1] - t[0]) / rate + 2 * SLACK_NS,
                        max(b - a for a, b in zip(t, t[1:])) / rate))
    return out


def interval_summary(intervals, bin_ns):
    """Range of H, dual rows as wide as a bin, and largest sample gap, by order and side."""
    summary = {}
    for arm in DUALS:
        for side in SIDES:
            found = [(h, gap) for a, s, h, gap in intervals if (a, s) == (arm, side)]
            if found:
                widths = [h for h, _ in found]
                summary.setdefault(arm, {})[side] = {
                    "rows": len(found), "min_H_ns": min(widths), "max_H_ns": max(widths),
                    "rows_H_ge_%dms" % (bin_ns // 1000000): sum(h >= bin_ns for h in widths),
                    "max_sample_gap_ns": max(gap for _, gap in found)}
    return summary


def clock_restart(rows, restart, reasons, bin_ns, intervals):
    """Clock gates and joint-progress bins of one restart of one clock condition. Appends
    the dual rows' interval_rows to intervals once the rates are known."""
    decoded = []
    for row in rows:
        ticks, lengths = {}, {}
        for side, words in sides_of(row):
            ticks[side], lengths[side] = decode_clock(words, len(words) - 3 * CLOCK_RECORDS)
            if any(b <= a for a, b in zip(ticks[side], ticks[side][1:])):
                reasons.append("restart%d block %d %s: %s clock not strictly increasing"
                               % (restart, row["block"], row["arm"], side))
                return None
        if row["block"] >= D.WARMUP_BLOCKS:
            decoded.append((row, ticks, lengths))

    result = {"restart": restart, "sides": {}}
    max_rate = {}
    for side in SIDES:
        rs, lags, rates = [], [], []
        for row, ticks, lengths in decoded:
            if row["arm"] != side:
                continue
            t, chunk = ticks[side], lengths[side]
            delta = [b - a for a, b in zip(t, t[1:])]
            rs.append(pearson(delta, chunk))
            lags.append(abs(pearson(delta[1:], chunk[:-1])))
            rates.append((t[-1] - t[0]) / row["elapsed_ns"])
        r, lag = median(rs), median(lags)
        max_rate[side] = max(rates)
        result["sides"][side] = {"median_r": r, "median_abs_lag1": lag,
                                 "max_solo_ticks_per_ns": max_rate[side]}
        if not r >= 0.95:
            reasons.append("restart%d: %s median r(ticks, length) %.4f below 0.95"
                           % (restart, side, r))
        if not lag < 0.8:
            reasons.append("restart%d: %s median |lag-1 correlation| %.4f not below 0.8"
                           % (restart, side, lag))
    intervals.extend(interval_rows(decoded, max_rate))

    for key, margin in (("bins", RATE_MARGIN), ("sensitivity_bins", SENSITIVITY_MARGIN)):
        rates = {s: margin * max_rate[s] for s in SIDES}
        pooled = {a: [0, 0] for a in SERIALS + DUALS}
        for row, ticks, _ in decoded:
            if len(ticks) == 1:
                side, = ticks
                spans = bounds(ticks[side], rates[side], row["elapsed_ns"])
                counted = None if any(lo > hi for lo, hi in spans) else ()
            else:
                counted = joint_bins(row, ticks, rates, bin_ns)
            if counted is None:
                if key == "bins":
                    reasons.append("restart%d block %d %s: impossible time bounds"
                                   % (restart, row["block"], row["arm"]))
                    return None
            elif counted:
                for i in (0, 1):
                    pooled[row["arm"]][i] += counted[i]
        result[key] = {a: {"joint": j, "full": f, "fraction": j / f if f else None}
                       for a, (j, f) in pooled.items()}
    for arm in SERIALS:
        if result["bins"][arm]["joint"]:
            reasons.append("restart%d: forced serial %s has %d joint bins"
                           % (restart, arm, result["bins"][arm]["joint"]))
    return result


def clock_condition(rows_of, route, bin_ns=BIN_NS, intervals=None):
    reasons = []
    intervals = [] if intervals is None else intervals
    restarts = [clock_restart(rows_of[r, "clock", route], r, reasons, bin_ns, intervals)
                for r in range(D.RESTARTS)]
    return {"valid": not reasons, "reasons": reasons,
            "restarts": [r for r in restarts if r is not None]}


def joint_criterion(bins):
    return bins["full"] >= MIN_FULL_BINS and 5 * bins["joint"] >= 4 * bins["full"]


def joint_failures(clock):
    return ["restart%d %s: joint bins below 80%% or under %d full bins"
            % (restart["restart"], arm, MIN_FULL_BINS)
            for restart in clock["restarts"] for arm in DUALS
            if not joint_criterion(restart["bins"][arm])]


def analyze_e06(rows_of, conditions, anomalies):
    clock = {condition_name("clock", route): clock_condition(rows_of, route)
             for route in ("compute", "native")}
    comparable = {}
    for route in ("compute", "native"):
        pairs = zip(conditions[condition_name("clock", route)]["restarts"],
                    conditions[condition_name("base", route)]["restarts"])
        comparable[route] = [
            {"restart": c["restart"], "clock_over_base_solo": solo_ratios(c, b),
             "within_1.25": solos_within(c, b, 5, 4)} for c, b in pairs]
    for name, result in clock.items():
        anomalies.extend("%s: %s" % (name, r) for r in result["reasons"])

    primary = clock["clock-compute"]
    timing = [conditions[n] for n in ("clock-compute", "base-compute")]
    why = []
    if not primary["valid"]:
        verdict = INCONCLUSIVE
        why.append("clock-compute fails its clock gates")
    elif any(t["verdict"] == INCONCLUSIVE for t in timing):
        verdict = INCONCLUSIVE
        why.append("clock-compute or base-compute fails the dual-skew requirement")
    else:
        if any(t["verdict"] != COMPRESSION for t in timing):
            why.append("clock-compute and base-compute do not both compress in every restart")
        if not all(c["within_1.25"] for c in comparable["compute"]):
            why.append("instrumented solo medians differ from base by more than a factor 1.25")
        why.extend(joint_failures(primary))
        verdict = NOT_ESTABLISHED if why else JOINT
    return {"verdict": verdict, "why": why, "clock": clock, "instrumentation": comparable}


# --- E06b clock by route ---------------------------------------------------------------

def analyze_e06b(rows_of, conditions, anomalies):
    routes = {}
    for mode, route in D.STUDIES["e06b"]:
        name = condition_name(mode, route)
        intervals = []
        clock = clock_condition(rows_of, route, E06B_BIN_NS, intervals)
        anomalies.extend("%s: %s" % (name, r) for r in clock["reasons"])
        why = []
        if not clock["valid"]:
            verdict = INCONCLUSIVE
            why.append("clock gates fail")
        elif conditions[name]["verdict"] == INCONCLUSIVE:
            verdict = INCONCLUSIVE
            why.append("dual-skew requirement fails")
        else:
            if conditions[name]["verdict"] != COMPRESSION:
                why.append("does not compress in every restart")
            why.extend(joint_failures(clock))
            verdict = NOT_ESTABLISHED if why else JOINT
        routes[name] = {"verdict": verdict, "why": why, "clock": clock,
                        "intervals": interval_summary(intervals, E06B_BIN_NS)}
    return {"verdict": "Reported per route", "bin_ns": E06B_BIN_NS, "routes": routes}


# --- E07 and E08 -----------------------------------------------------------------------

def analyze_e07(conditions, anomalies):
    reference = conditions["base-compute"]
    routes = {}
    for route in ("same", "second", "native"):
        name = condition_name("base", route)
        pairs = [{"restart": t["restart"], "solo_over_compute": solo_ratios(t, c),
                  "within_1.10": solos_within(t, c, 11, 10)}
                 for t, c in zip(conditions[name]["restarts"], reference["restarts"])]
        eligible = (all(p["within_1.10"] for p in pairs)
                    and INCONCLUSIVE not in (conditions[name]["verdict"], reference["verdict"]))
        if not eligible:
            anomalies.append("%s: not eligible for comparison with base-compute" % name)
        routes[name] = {"comparison_eligible": eligible, "restarts": pairs}
    return {"verdict": "Reported per route", "comparison_with_base_compute": routes}


def analyze_e08(conditions):
    ratios = {}
    for route in ("compute", "native"):
        pairs = zip(conditions[condition_name("heavy", route)]["restarts"],
                    conditions[condition_name("wide", route)]["restarts"])
        ratios[route] = [{"restart": h["restart"], "C_heavy_over_C_wide": h["C"] / w["C"]}
                         for h, w in pairs]
    return {"verdict": "Reported per workload", "ratio_of_ratios": ratios}


def analyze(outdir):
    outdir = Path(outdir)
    reasons, anomalies = [], []
    study, rows_of = load_study(outdir, reasons, anomalies)
    for (_, mode, _), rows in rows_of.items():
        for row in rows:
            row["mode"] = mode
    if study is not None:
        reasons.extend(check_outputs(rows_of))
    if reasons:
        return {"study": study, "verdict": INCONCLUSIVE, "reasons": reasons,
                "anomalies": anomalies}
    conditions = {
        condition_name(mode, route): condition_timing(
            [restart_timing(rows_of[r, mode, route], r) for r in range(D.RESTARTS)])
        for mode, route in D.STUDIES[study]}
    for name, result in conditions.items():
        anomalies.extend("%s restart%d: dual skew requirement not met" % (name, r["restart"])
                         for r in result["restarts"] if not r["timing_valid"])
    if study == "e06":
        specific = analyze_e06(rows_of, conditions, anomalies)
    elif study == "e06b":
        specific = analyze_e06b(rows_of, conditions, anomalies)
    elif study == "e07":
        specific = analyze_e07(conditions, anomalies)
    else:
        specific = analyze_e08(conditions)
    return dict({"study": study, "reasons": [], "conditions": conditions}, **specific,
                anomalies=anomalies, scope=SCOPE[study])


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("usage: python3 analyze.py OUTDIR")
    result = analyze(sys.argv[1])
    text = json.dumps(result, indent=1)
    (Path(sys.argv[1]) / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
