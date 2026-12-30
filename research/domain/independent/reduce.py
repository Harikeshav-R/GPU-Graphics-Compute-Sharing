#!/usr/bin/env python3
"""Independent E06-E08 reducer, written from DOMAIN.md (and LAUNCH.md) only.

E06b (from the lead's brief): E07's routes in clock mode, 2 ms bins, per-route E06
clock and compression criteria, no base-run instrumentation gate. Plus a secondary,
verdict-free diagnostic from stderr `bracket START_NS END_NS` lines: per process and
side, t_host = a*tick + b (+-2000 ns), bounded over the whole feasible (a, b) region.

usage: reduce.py OUTDIR [--evidence ATTEMPT_DIR] [-o RESULT.json]
"""
import argparse
import csv
import ctypes
import hashlib
import json
import math
import re
import subprocess
import sys
import tarfile
import tempfile
from fractions import Fraction
from pathlib import Path
from statistics import median

M64 = (1 << 64) - 1
ARMS = ("gfx", "ptx", "gp", "pg", "dual_gp", "dual_pg")
DUALS = ("dual_gp", "dual_pg")
HEADER = ["block", "arm", "seed", "gfx_rounds", "ptx_rounds", "elapsed_ns", "skew_ns",
          "gfx_checked", "ptx_checked", "words"]
ROUNDS = {"base": 1048576, "clock": 1048576, "wide": 65536, "heavy": 65536}
CHECKED = {"base": (1, 32), "clock": (772, 803), "wide": (65536, 4096), "heavy": (65536, 65536)}
EMITTED = {"base": (1, 32), "clock": (772, 803), "wide": (256, 256), "heavy": (256, 256)}
CONDITIONS = {
    "e06": [("clock", "compute"), ("clock", "native"), ("base", "compute"), ("base", "native")],
    "e06b": [("clock", "compute"), ("clock", "same"), ("clock", "second"), ("clock", "native")],
    "e07": [("base", "compute"), ("base", "same"), ("base", "second"), ("base", "native")],
    "e08": [("wide", "compute"), ("wide", "native"), ("heavy", "compute"), ("heavy", "native")],
}
RESTARTS, BLOCKS, WARMUP = 4, 8, 2
POISON = 0xA5A5A5A5
BIN_NS = {"e06": 1_000_000, "e06b": 2_000_000}
BRACKET = re.compile(r"(?:host: )?bracket (\d+) (\d+)")


def out64(s):
    z = (s + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def schedule(restart, blocks):
    for b in range(blocks):
        key = out64((out64(42 + restart) + b) & M64)
        order, state = list(ARMS), key
        for i in range(5, 0, -1):
            j = out64(state) % (i + 1)
            state = (state + 0x9E3779B97F4A7C15) & M64
            order[i], order[j] = order[j], order[i]
        for arm in order:
            yield b, arm, out64((key + 1 + ARMS.index(arm)) & M64) & 0xFFFFFFFF


def sides(arm):
    return (0,) if arm == "gfx" else (1,) if arm == "ptx" else (0, 1)


class Oracle:
    def __init__(self, directory):
        lib = Path(directory) / "oracle.so"
        src = Path(__file__).with_name("oracle.c")
        subprocess.run(["cc", "-O3", "-mcpu=native" if sys.platform == "darwin" else "-march=native",
                        "-shared", "-fPIC", str(src), "-o", str(lib)], check=True)
        self.lib = ctypes.CDLL(str(lib))
        u32, p = ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)
        self.lib.chain256.argtypes = [u32, u32, p]
        self.lib.clock_replay.argtypes = [u32, p, p, p, p]
        self.cache = {}

    def chain(self, s, rounds):
        key = (s, rounds)
        if key not in self.cache:
            out = (ctypes.c_uint32 * 256)()
            self.lib.chain256(s, rounds, out)
            self.cache[key] = list(out)
        return self.cache[key]

    def clock(self, s, tlow):
        t = (ctypes.c_uint32 * 257)(*tlow)
        before, length, final = (ctypes.c_uint32 * 257)(), (ctypes.c_uint32 * 256)(), (ctypes.c_uint32 * 32)()
        self.lib.clock_replay(s, t, before, length, final)
        return list(before), list(length), list(final)

    def side(self, mode, side, seed, words):
        """Replay one side's emitted words. Returns (expected_words, clock_record|None)."""
        s = seed ^ 0x80000000 if side == 0 else seed
        lanes = 1 if side == 0 else 32
        if mode == "clock":
            stamps = words[lanes:]
            tlow, thigh = stamps[0::3], stamps[1::3]
            before, length, final = self.clock(s, tlow)
            expected = final[:lanes]
            for lo, hi, x in zip(tlow, thigh, before):
                expected += (lo, hi, x)
            ticks = [hi << 32 | lo for lo, hi in zip(tlow, thigh)]
            return expected, (ticks, length)
        x = self.chain(s, ROUNDS[mode])
        if mode == "base":
            return x[:lanes], None
        return [v ^ i for i, v in enumerate(x)], None


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    dx, dy = [v - mx for v in x], [v - my for v in y]
    den = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return sum(a * b for a, b in zip(dx, dy)) / den if den else math.nan


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_evidence(evidence, hashes, problems):
    """SHA256SUMS over collected files; provenance/build/manifest digests against them and the snapshot."""
    def listing(name):
        lines = (evidence / name).read_text().splitlines()
        return {path.removeprefix("./"): digest for digest, path in (l.split(maxsplit=1) for l in lines if l)}

    counts = {}
    sums = listing("SHA256SUMS")
    for rel, digest in sums.items():
        if not (evidence / rel).is_file() or sha(evidence / rel) != digest:
            problems.append(f"SHA256SUMS mismatch: {rel}")
    counts["SHA256SUMS"] = len(sums)
    unlisted = sorted(str(p.relative_to(evidence)) for p in evidence.rglob("*")
                      if p.is_file() and p.name != "SHA256SUMS" and str(p.relative_to(evidence)) not in sums)
    with tarfile.open(evidence / "source.tar.gz") as archive:
        snapshot = {m.name.removeprefix("./"): hashlib.sha256(archive.extractfile(m).read()).hexdigest()
                    for m in archive.getmembers() if m.isfile()}
    manifest = listing("manifest.sha256")
    for rel, digest in manifest.items():
        if snapshot.get(rel) != digest:
            problems.append(f"manifest/snapshot mismatch: {rel}")
    counts["manifest"] = len(manifest)
    if (evidence / "DOMAIN.submitted.md").is_file() and sha(evidence / "DOMAIN.submitted.md") != snapshot.get("DOMAIN.md"):
        problems.append("DOMAIN.submitted.md differs from snapshot DOMAIN.md")
    built = listing("build.sha256")
    for rel, digest in built.items():
        if (evidence / rel).is_file() and sha(evidence / rel) != digest:
            problems.append(f"build.sha256 mismatch: {rel}")
    for rel, digest in hashes.items():
        key = rel.removeprefix("../") if rel.startswith("../") else f"domain/{rel}"
        known = [d for d in (snapshot.get(key), built.get(rel)) if d]
        if not known or any(d != digest for d in known):
            problems.append(f"provenance hash unverified: {rel}")
    counts["provenance"] = len(hashes)
    counts["not_in_SHA256SUMS"] = unlisted
    return counts


def check_stderr(text, mode, route, problems, name):
    lines = text.splitlines()
    host = [l for l in lines if l.startswith("host: ")]

    def only(prefix):
        found = [l for l in host if l.startswith("host: " + prefix)]
        if len(found) != 1:
            problems.append(f"{name}: {len(found)} '{prefix}' lines")
            return ""
        return found[0]

    if only("mode=") != f"host: mode={mode} route={route}":
        problems.append(f"{name}: mode/route line")
    if only("uuid_match=") != "host: uuid_match=1":
        problems.append(f"{name}: uuid_match")
    module = f"module={'wide' if mode in ('wide', 'heavy') else mode}.ptx"
    backend = only("backend=").split()
    kind = "backend=native" if route == "native" else "backend=embedded"
    if kind not in backend or module not in backend:
        problems.append(f"{name}: backend line {backend}")
    chosen = dict(t.split("=", 1) for t in only("chosen ").split() if "=" in t)
    try:
        g, p, gi, pi = chosen["gfx_family"], chosen["ptx_family"], chosen["gfx_index"], chosen["ptx_index"]
        ok = gi == "0" and chosen["priority"] == "1.0"
        ok &= {"compute": p != g and pi == "0", "same": p == g and pi == "0",
               "second": p == g and pi == "1", "native": p != g and pi == "native"}[route]
    except KeyError:
        ok = False
    if not ok:
        problems.append(f"{name}: queue choice {chosen}")
    for side in ("gfx", "ptx"):
        only(f"wrong_seed_rejected side={side}")
    return [l for l in lines if not l.startswith("host: ")]


def check_clocks(snapshot, problems, what):
    try:
        lines = [l for l in snapshot["output"].splitlines() if l.strip()]
        rows = list(csv.reader(lines, skipinitialspace=True))
        ok = snapshot["exit"] == 0 and len(rows) == 2 and len(rows[1]) == 9 == len(rows[0]) \
            and all(rows[1]) and rows[1][-1].strip() == "Disabled"
    except (KeyError, TypeError, AttributeError):
        ok, rows = False, []
    if not ok:
        problems.append(f"{what}: incomplete or non-MIG-disabled clock snapshot")
        return None
    return dict(zip(rows[0], rows[1]))


def load_rows(path, mode, restart, blocks, oracle, problems, name):
    with open(path, newline="") as handle:
        table = list(csv.reader(handle))
    expected_rows = list(schedule(restart, blocks))
    if not table or table[0] != HEADER or len(table) - 1 != len(expected_rows):
        problems.append(f"{name}: header or row count")
        return []
    rows = []
    for number, (raw, (block, arm, seed)) in enumerate(zip(table[1:], expected_rows), 1):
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
        active = sides(arm)
        if (ints["block"], record["arm"], ints["seed"]) != (block, arm, seed):
            problems.append(f"{where}: schedule mismatch")
        if (ints["gfx_rounds"], ints["ptx_rounds"]) != (ROUNDS[mode],) * 2:
            problems.append(f"{where}: rounds")
        checked = tuple(CHECKED[mode][s] if s in active else 0 for s in (0, 1))
        if (ints["gfx_checked"], ints["ptx_checked"]) != checked:
            problems.append(f"{where}: checked counts")
        elapsed, skew = ints["elapsed_ns"], ints["skew_ns"]
        if elapsed <= 0 or not 0 <= skew <= elapsed or (arm not in DUALS and skew):
            problems.append(f"{where}: timing elapsed={elapsed} skew={skew}")
        if len(words) != sum(EMITTED[mode][s] for s in active):
            problems.append(f"{where}: word count {len(words)}")
            continue
        row = {"block": block, "arm": arm, "elapsed": elapsed, "skew": skew, "clock": {}}
        offset = 0
        for side in active:
            chunk = words[offset:offset + EMITTED[mode][side]]
            offset += len(chunk)
            expected, clock = oracle.side(mode, side, seed, chunk)
            if chunk != expected:
                bad = next(i for i, (a, b) in enumerate(zip(chunk, expected)) if a != b)
                problems.append(f"{where}: side {side} replay differs first at word {bad}")
            s = seed ^ 0x80000000 if side == 0 else seed
            values = expected
            if mode == "clock":
                lanes = 1 if side == 0 else 32
                values = expected[:lanes] + expected[lanes + 2::3]
                if any(b <= a for a, b in zip(clock[0], clock[0][1:])):
                    row.setdefault("nonmonotonic", []).append(side)
                row["clock"][side] = clock
            clear = ~s & 0xFFFFFFFF if mode in ("wide", "heavy") and side == 0 else POISON
            if POISON in values or clear in values:
                problems.append(f"{where}: expected word equals poison/clear value")
        rows.append(row)
    return rows


def timing(rows, anomalies, name):
    measured = [r for r in rows if r["block"] >= WARMUP]
    med = {a: median(r["elapsed"] for r in measured if r["arm"] == a) for a in ARMS}
    for r in rows:
        if r["block"] < WARMUP and r["elapsed"] > 1.5 * med[r["arm"]]:
            anomalies.append(f"{name}: warm-up outlier block {r['block']} {r['arm']} "
                             f"{r['elapsed']} ns vs median {med[r['arm']]:.0f}")
    dual = max(med["dual_gp"], med["dual_pg"])
    c = dual / min(med["gp"], med["pg"])
    q = dual / (med["gfx"] + med["ptx"])
    limit = 0.10 * min(med["gfx"], med["ptx"])
    good = {a: sum(r["skew"] < limit for r in measured if r["arm"] == a) for a in DUALS}
    return {"median_ns": med, "C": c, "Q": q, "compresses": c <= 0.80 and q <= 0.80,
            "skew_ok_rows": good, "skew_ok": all(n >= 5 for n in good.values()),
            "max_skew_ns": {a: max(r["skew"] for r in measured if r["arm"] == a) for a in DUALS}}


def label(restarts):
    if not all(t["skew_ok"] for t in restarts):
        return "Inconclusive"
    count = sum(t["compresses"] for t in restarts)
    return "Candidate compression" if count == 4 else "Criterion not met" if not count else "Mixed"


def bounds(row, side, rate):
    ticks = row["clock"][side][0]
    t0, t1, total = ticks[0], ticks[-1], row["elapsed"]
    return [(max(0.0, (t - t0) / rate - 2000), min(float(total), total - (t1 - t) / rate + 2000))
            for t in ticks]


def progress_bins(box, total, width):
    """Full bins (closed) wholly containing the bounds of two consecutive checkpoints."""
    found = set()
    for (lo0, hi0), (lo1, hi1) in zip(box, box[1:]):
        lo, hi = min(lo0, lo1), max(hi0, hi1)
        k = int(lo // width)
        if 0 <= k < total // width and hi <= (k + 1) * width and lo0 <= hi0 and lo1 <= hi1:
            found.add(k)
    return found


def envelope(lines, left, right):
    """Vertices (a, value) of max(c + m*a) over [left, right], exact."""
    a = left
    c, m = max(lines, key=lambda l: (l[0] + l[1] * a, l[1]))
    points = [(a, c + m * a)]
    while True:
        cuts = [(Fraction(c - c2, m2 - m), -m2, c2) for c2, m2 in lines if m2 > m]
        cuts = [cut for cut in cuts if cut[0] > a]
        if not cuts or min(cuts)[0] >= right:
            break
        a, slope, c = min(cuts)
        m = -slope
        points.append((a, c + m * a))
    points.append((right, max(c2 + m2 * right for c2, m2 in lines)))
    return points


def affine_region(spans):
    """spans: (first_tick, last_tick, start_ns, end_ns). Exact feasible set of a > 0, b with
    a*first + b >= start - 2001 and a*last + b <= end + 2001 (1 ns for timer truncation)."""
    base = min(s[0] for s in spans)
    lower = [(start - 2001, -(first - base)) for first, _, start, _ in spans]  # b >= c + m*a
    upper = [(-(end + 2001), last - base) for _, last, _, end in spans]       # -b >= c + m*a
    low, high = Fraction(0), None
    for c, m in lower:
        for d, n in upper:
            # feasibility: c + m*a <= -(d + n*a), i.e. (m + n)*a <= -(c + d)
            slope, room = m + n, -(c + d)
            if slope > 0:
                high = Fraction(room, slope) if high is None else min(high, Fraction(room, slope))
            elif slope < 0:
                low = max(low, Fraction(room, slope))
            elif room < 0:
                return None
    if high is None or high <= 0 or low > high:
        return None
    return {"base": base, "a": (low, high),
            "low": [(float(a), float(v)) for a, v in envelope(lower, low, high)],
            "high": [(float(a), float(-v)) for a, v in envelope(upper, low, high)]}


def affine_analysis(restarts_rows, width):
    """Secondary diagnostic; never enters a verdict."""
    result = []
    for rows in restarts_rows:
        regions, info = {}, {"sides": {}, "impossible_maps": [], "bins_clipped_to_row": {}, "bins_unclipped": {}, "rows": []}
        for side, name in enumerate(("gfx", "ptx")):
            active = [x for x in rows if side in x["clock"]]
            spans = [(x["clock"][side][0][0], x["clock"][side][0][-1], x["start"], x["start"] + x["elapsed"])
                     for x in active]
            ticks = [t for x in active for t in x["clock"][side][0]]
            increasing = all(a < b for a, b in zip(ticks, ticks[1:]))
            regions[side] = region = affine_region(spans) if increasing else None
            if region is None:
                info["impossible_maps"].append(name)
            else:
                info["sides"][name] = {"rows": len(spans), "a_ns_per_tick": [float(v) for v in region["a"]]}
        for x in (v for v in rows if v["block"] >= WARMUP):
            if any(regions[side] is None for side in x["clock"]):
                continue
            total = x["elapsed"]
            record = {"block": x["block"], "arm": x["arm"], "full": total // width,
                      "median_width_ns": {}, "progress": {}}
            found = {False: [], True: []}
            for side, (ticks, _) in x["clock"].items():
                region, name = regions[side], ("gfx", "ptx")[side]
                box = []
                for tick in ticks:
                    d = tick - region["base"]
                    box.append((min(a * d + b for a, b in region["low"]) - 2001 - x["start"],
                                max(a * d + b for a, b in region["high"]) + 2001 - x["start"]))
                clipped_box = [(max(0.0, lo), min(float(total), hi)) for lo, hi in box]
                record["median_width_ns"][name] = median(hi - lo for lo, hi in clipped_box)
                found[False].append(progress_bins(box, total, width))
                found[True].append(progress_bins(clipped_box, total, width))
                record["progress"][name] = len(found[True][-1])
            for clipped, key in ((False, "bins_unclipped"), (True, "bins_clipped_to_row")):
                t = info[key].setdefault(x["arm"], {"full": 0, "joint": 0, "gfx": 0, "ptx": 0})
                t["full"] += total // width
                for side, progress in zip(x["clock"], found[clipped]):
                    t[("gfx", "ptx")[side]] += len(progress)
                if len(found[clipped]) == 2:
                    t["joint"] += len(found[clipped][0] & found[clipped][1])
            if len(found[True]) == 2:
                record["joint"] = len(found[True][0] & found[True][1])
            info["rows"].append(record)
        info["serial_control"] = {}
        for arm in ("gp", "pg"):
            t = info["bins_clipped_to_row"].get(arm)
            info["serial_control"][arm] = bool(t and t["full"] and not t["joint"]
                                               and min(t["gfx"], t["ptx"]) >= 0.30 * t["full"])
        result.append(info)
    return {"restarts": result,
            "serial_control_qualified": all(all(i["serial_control"].values()) for i in result)}


def clock_analysis(restarts_rows, width, per_row):
    result = {"restarts": [], "failures": []}
    for r, rows in enumerate(restarts_rows):
        measured = [x for x in rows if x["block"] >= WARMUP]
        info = {"sides": {}, "bins": {}}
        for x in rows:
            if x.get("nonmonotonic"):
                result["failures"].append(f"restart{r} block{x['block']} {x['arm']}: ticks not strictly increasing")
        if any(x.get("nonmonotonic") for x in rows):
            result["restarts"].append(info)
            continue
        rates = {}
        for side, arm in enumerate(("gfx", "ptx")):
            same, lag, per_ns = [], [], []
            for x in (v for v in measured if v["arm"] == arm):
                ticks, length = x["clock"][side]
                delta = [b - a for a, b in zip(ticks, ticks[1:])]
                same.append(pearson(delta, length))
                lag.append(abs(pearson(delta[1:], length[:-1])))
                per_ns.append((ticks[-1] - ticks[0]) / x["elapsed"])
            rates[side] = 1.05 * max(per_ns)
            stat = {"r_length": median(same), "abs_r_previous": median(lag),
                    "rate_ticks_per_ns": rates[side], "solo_ticks_per_ns": per_ns}
            info["sides"][arm] = stat
            if not (stat["r_length"] >= 0.95 and stat["abs_r_previous"] < 0.8):
                result["failures"].append(
                    f"restart{r} {arm}: correlation r={stat['r_length']} lag={stat['abs_r_previous']}")
        table = info.setdefault("rows", []) if per_row else None
        for factor, key in ((1.05, "bins"), (1.10, "bins_sensitivity_1.10")):
            tally = info.setdefault(key, {})
            widths = []
            for x in measured:
                prog = []
                for side in x["clock"]:  # 0 = gfx, 1 = ptx
                    box = bounds(x, side, rates[side] * factor / 1.05)
                    if factor == 1.05:
                        bad = sum(lo > hi for lo, hi in box)
                        if bad:
                            result["failures"].append(
                                f"restart{r} block{x['block']} {x['arm']} side{side}: {bad} impossible bounds")
                        widths.append((x["arm"], ("gfx", "ptx")[side], median(hi - lo for lo, hi in box)))
                    prog.append(progress_bins(box, x["elapsed"], width))
                if len(prog) == 2:
                    t = tally.setdefault(x["arm"], {"full": 0, "joint": 0, "gfx": 0, "ptx": 0})
                    t["full"] += x["elapsed"] // width
                    t["joint"] += len(prog[0] & prog[1])
                    t["gfx"] += len(prog[0])
                    t["ptx"] += len(prog[1])
                if factor == 1.05 and per_row:
                    record = {"block": x["block"], "arm": x["arm"], "elapsed_ns": x["elapsed"],
                              "full": x["elapsed"] // width, "H_ns": {}, "progress": {}}
                    record["max_gap_ns"] = {}
                    for side, found in zip(x["clock"], prog):
                        ticks, name = x["clock"][side][0], ("gfx", "ptx")[side]
                        record["H_ns"][name] = x["elapsed"] - (ticks[-1] - ticks[0]) / rates[side] + 4000
                        record["progress"][name] = len(found)
                        record["max_gap_ns"][name] = max(b - a for a, b in zip(ticks, ticks[1:])) / rates[side]
                    if len(prog) == 2:
                        record["joint"] = len(prog[0] & prog[1])
                    table.append(record)
            if factor == 1.05:
                info["median_bound_width_ns"] = {
                    f"{a}:{n}": median(w for b, m, w in widths if (b, m) == (a, n))
                    for a, n in sorted({(b, m) for b, m, _ in widths})}
        for arm in ("gp", "pg"):
            if info["bins"][arm]["joint"]:
                result["failures"].append(f"restart{r} {arm}: {info['bins'][arm]['joint']} joint bins (serial)")
        for tally in (info["bins"], info["bins_sensitivity_1.10"]):
            for t in tally.values():
                t["fraction"] = t["joint"] / t["full"] if t["full"] else None
        result["restarts"].append(info)
    result["gates_pass"] = not result["failures"]
    return result


def h_summary(clock, width):
    out = {}
    rows = [row for info in clock["restarts"] for row in info.get("rows", [])]
    for arm in ARMS:
        for side in ("gfx", "ptx"):
            found = [r for r in rows if r["arm"] == arm and side in r["H_ns"]]
            if found:
                h = [r["H_ns"][side] for r in found]
                out[f"{arm}:{side}"] = {"H_min_ns": min(h), "H_max_ns": max(h),
                                        "max_gap_ns": max(r["max_gap_ns"][side] for r in found)}
                if arm in DUALS:
                    out[f"{arm}:{side}"]["blind_rows"] = sum(v >= width for v in h)
    return out


def analyze(outdir, evidence=None):
    problems, anomalies = [], []
    status = json.loads((outdir / "status.json").read_text())
    provenance = json.loads((outdir / "provenance.json").read_text())
    study = status["study"]
    conditions = CONDITIONS[study]
    plan = [("conditioning/base-compute", "base", "compute", None, 0, 2)]
    for r in range(RESTARTS):
        for mode, route in conditions[r:] + conditions[:r]:
            plan.append((f"restart{r}/{mode}-{route}", mode, route, r, r, BLOCKS))
    names = [p[0] for p in plan]

    protocol = provenance["protocol"]
    wanted = {"master_seed": 42, "restarts": RESTARTS, "blocks": BLOCKS, "warmup_blocks": WARMUP,
              "conditions": [list(c) for c in conditions], "order": names}
    for key, value in wanted.items():
        if protocol.get(key) != value:
            problems.append(f"protocol.{key} = {protocol.get(key)}")
    for mode, _ in conditions:
        if protocol.get("rounds", {}).get(mode) != ROUNDS[mode]:
            problems.append(f"protocol.rounds[{mode}]")
    if provenance.get("study") != study or status.get("complete") is not True or status.get("error"):
        problems.append(f"status incomplete/error: {status.get('error')}")
    hashes = provenance.get("sha256") or {}
    if not hashes:
        problems.append("provenance has no sha256")
    checked_files = check_evidence(evidence, hashes, problems) if evidence else None

    processes = status["processes"]
    if [p["name"] for p in processes] != names:
        problems.append("process set/order mismatch: " + str([p["name"] for p in processes]))
    by_name = {p["name"]: p for p in processes}
    data, clocks, previous_end = {}, [], ""
    with tempfile.TemporaryDirectory() as scratch:
        oracle = Oracle(scratch)
        for name, mode, route, restart, seed_restart, blocks in plan:
            proc = by_name.get(name)
            if proc is None:
                continue
            if (proc["mode"], proc["route"], proc["restart"]) != (mode, route, restart):
                problems.append(f"{name}: status mode/route/restart")
            if proc["exit"] != 0 or proc["argv"] != ["./host", mode, route]:
                problems.append(f"{name}: exit {proc['exit']} argv {proc['argv']}")
            if not previous_end <= proc["launched_utc"] <= proc["ended_utc"]:
                problems.append(f"{name}: process timestamps overlap or unordered")
            previous_end = proc["ended_utc"]
            for when in ("clocks_before", "clocks_after"):
                snap = check_clocks(proc[when], problems, f"{name} {when}")
                if snap:
                    clocks.append({"process": name, "when": when, **snap})
            csv_path, err_path = outdir / f"{name}.csv", outdir / f"{name}.stderr"
            if not csv_path.is_file() or not err_path.is_file():
                problems.append(f"{name}: missing csv/stderr")
                continue
            if sha(csv_path) != proc["csv_sha256"] or sha(err_path) != proc["stderr_sha256"]:
                problems.append(f"{name}: csv/stderr hash")
            other = check_stderr(err_path.read_text(errors="replace"), mode, route, problems, name)
            bracketed = study == "e06b" and mode == "clock"
            if bracketed:
                text = err_path.read_text(errors="replace")
                spans = [(int(m[1]), int(m[2])) for m in map(BRACKET.fullmatch, text.splitlines()) if m]
                other = [line for line in other if not BRACKET.fullmatch(line)]
            anomalies += [f"{name}: stderr: {line}" for line in other]
            rows = load_rows(csv_path, mode, seed_restart, blocks, oracle, problems, name)
            if bracketed:
                if (len(spans) != len(rows) or len(rows) != blocks * len(ARMS) or spans[0][0] != 0
                        or any(end - start != row["elapsed"] for (start, end), row in zip(spans, rows))
                        or any(b[0] < a[1] for a, b in zip(spans, spans[1:]))):
                    problems.append(f"{name}: bracket lines ({len(spans)}) do not match rows")
                for (start, _), row in zip(spans, rows):
                    row["start"] = start
            if proc["rows"] != blocks * len(ARMS):
                problems.append(f"{name}: status rows {proc['rows']}")
            data[name] = rows

    result = {"study": study, "outdir": str(outdir), "rows_replayed": sum(map(len, data.values())),
              "evidence_checks": checked_files, "problems": problems,
              "anomalies": anomalies, "clock_snapshots": clocks}
    if problems:
        result["verdict"] = "Inconclusive"
        return result

    report = {}
    for mode, route in conditions:
        name = f"{mode} {route}"
        restarts = [data[f"restart{r}/{mode}-{route}"] for r in range(RESTARTS)]
        times = [timing(rows, anomalies, f"restart{r} {name}") for r, rows in enumerate(restarts)]
        report[name] = {"label": label(times), "restarts": times}
        if mode == "clock":
            report[name]["clock"] = clock_analysis(restarts, BIN_NS.get(study, BIN_NS["e06"]), study == "e06b")
        if study == "e06b":
            report[name]["affine_diagnostic"] = affine_analysis(restarts, BIN_NS[study])
            report[name]["H_summary"] = h_summary(report[name]["clock"], BIN_NS[study])
    result["conditions"] = report

    def solo_within(a, b, factor):
        return [all(max(x["median_ns"][s], y["median_ns"][s]) <= factor * min(x["median_ns"][s], y["median_ns"][s])
                    for s in ("gfx", "ptx"))
                for x, y in zip(report[a]["restarts"], report[b]["restarts"])]

    def primary_of(clock):
        return [{a: bool(a in info["bins"] and info["bins"][a]["full"] >= 30
                         and info["bins"][a]["fraction"] >= 0.80) for a in DUALS}
                for info in clock["clock"]["restarts"]]

    if study == "e06b":
        routes = {}
        for name, cond in report.items():
            primary = primary_of(cond)
            compress = all(t["compresses"] for t in cond["restarts"])
            gates = cond["clock"]["gates_pass"]
            if not gates or cond["label"] == "Inconclusive":
                verdict = "Inconclusive"
            elif all(all(p.values()) for p in primary) and compress:
                verdict = "Candidate joint progress"
            else:
                verdict = "Not established"
            routes[name] = {"verdict": verdict, "primary": primary, "compresses": compress, "clock_gates": gates}
        result["e06b"] = routes
        result["verdict"] = {n: v["verdict"] for n, v in routes.items()}
    elif study == "e06":
        clock, base = report["clock compute"], report["base compute"]
        primary = primary_of(clock)
        within = solo_within("clock compute", "base compute", 1.25)
        compress = all(t["compresses"] for c in (clock, base) for t in c["restarts"])
        result["e06"] = {"primary": primary, "both_compress": compress, "solo_within_1.25": within,
                         "clock_gates": clock["clock"]["gates_pass"]}
        if not clock["clock"]["gates_pass"] or "Inconclusive" in (clock["label"], base["label"]):
            verdict = "Inconclusive"
        elif all(all(p.values()) for p in primary) and compress and all(within):
            verdict = "Candidate joint progress"
        else:
            verdict = "Not established"
        result["verdict"] = verdict
    elif study == "e07":
        ref = "base compute"
        eligible = {}
        for name, cond in report.items():
            if name != ref:
                within = solo_within(name, ref, 1.10)
                eligible[name] = {"solo_within_1.10": within,
                                  "comparison_eligible": all(within) and "Inconclusive" not in
                                  (cond["label"], report[ref]["label"])}
        result["e07"] = eligible
        result["verdict"] = {n: c["label"] for n, c in report.items()}
    else:
        result["e08"] = {"C_heavy_over_C_wide": {
            route: [h["C"] / w["C"] for h, w in zip(report[f"heavy {route}"]["restarts"],
                                                    report[f"wide {route}"]["restarts"])]
            for route in ("compute", "native")}}
        result["verdict"] = {n: c["label"] for n, c in report.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--evidence", type=Path, help="attempt directory: verify checksums, snapshot and provenance")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.outdir, args.evidence)
    text = json.dumps(result, indent=1)
    if args.output:
        args.output.write_text(text + "\n")
    brief = {k: result[k] for k in ("study", "rows_replayed", "evidence_checks", "verdict")}
    brief["problems"] = result["problems"][:20]
    brief["problem_count"] = len(result["problems"])
    brief["restarts"] = {n: {"label": c["label"], "C": [round(t["C"], 4) for t in c["restarts"]],
                             "Q": [round(t["Q"], 4) for t in c["restarts"]]}
                         for n, c in result.get("conditions", {}).items()}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
