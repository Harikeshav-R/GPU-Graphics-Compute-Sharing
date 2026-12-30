#!/usr/bin/env python3
"""E06b secondary diagnostic. Usage: python3 -B affine.py OUTDIR   (writes OUTDIR/affine.json)

Clock processes only, collected with DOMAIN_BRACKETS=1. CONDITIONAL on an assumption: within
one process, each side's device clock maps to the host clock as ns = a*tick + b +- 2000 ns
with one a > 0 and b for all rows. Nothing guarantees this (e.g. across SM migration); the
two sides are fitted independently and share no epoch. Outputs are not replayed here and no
primary verdict is affected.

Each side's feasible (a, b) polygon is clipped, in exact rational arithmetic, by every active
row (warm-ups included): the first mapped tick is >= start - 2000 and the last <= end + 2000.
Printed host times are truncated, so both limits are relaxed by a further 1 ns. A checkpoint's
bounds are the polygon extrema +- 2000 ns, clipped to its row. A side is unavailable for a
process if its ticks are not strictly increasing within and across rows or the polygon is empty.

A restart's serial control is qualified only if, in each serial order, each side progresses in
at least 30% of full 2 ms bins and no bin is joint. Only then can an absence of joint dual
bins be read as a negative.
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

import analyze as P

D = P.D
SIDES = P.SIDES
SERIALS = P.SERIALS
BIN_NS = P.E06B_BIN_NS
SLACK_NS = P.SLACK_NS
ROUND_NS = 1  # host times are truncated to whole ns
ASSUMPTION = ("conditional on host_ns = a*tick + b +- 2000 ns (a > 0), one map per process "
              "and side; no migration guarantee, no shared epoch between sides")


class Unavailable(ValueError):
    pass


def clip(polygon, ca, cb, limit):
    """The part of a convex polygon [(a, b)] with ca*a + cb*b <= limit."""
    out = []
    for i, p in enumerate(polygon):
        q = polygon[i - 1]
        dp = ca * p[0] + cb * p[1] - limit
        dq = ca * q[0] + cb * q[1] - limit
        if dp * dq < 0:
            s = dq / (dq - dp)
            out.append((q[0] + s * (p[0] - q[0]), q[1] + s * (p[1] - q[1])))
        if dp <= 0:
            out.append(p)
    return out


def fit(rows):
    """(origin tick, vertices) for one side of one process; rows is [(start, end, ticks)] in
    execution order. b is the mapped host time of the origin tick."""
    if not rows:
        raise Unavailable("no active rows")
    previous = None
    for _, _, ticks in rows:
        for t in ticks:
            if previous is not None and t <= previous:
                raise Unavailable("ticks not strictly increasing within and across rows")
            previous = t
    origin = rows[0][2][0]
    pad = SLACK_NS + ROUND_NS
    # a row of one tick bounds no rate
    rates = [Fraction(end - start + 2 * pad, ticks[-1] - ticks[0])
             for start, end, ticks in rows if ticks[-1] > ticks[0]]
    if not rates:
        raise Unavailable("unbounded rate")
    top = min(rates)
    low, high = Fraction(rows[0][0] - pad), Fraction(rows[0][1] + pad)
    polygon = [(Fraction(0), low), (top, low), (top, high), (Fraction(0), high)]
    for start, end, ticks in rows:
        polygon = clip(polygon, origin - ticks[0], -1, pad - start)  # first mapped >= start-pad
        polygon = clip(polygon, ticks[-1] - origin, 1, end + pad)  # last mapped <= end+pad
        if not polygon:
            break
    if not any(a > 0 for a, _ in polygon):
        raise Unavailable("no feasible map with a > 0")
    return origin, polygon


def integer_vertices(polygon):
    """[(an, bn, d)] with a = an/d and b = bn/d, to evaluate extrema in integers."""
    return [(a.numerator * b.denominator, b.numerator * a.denominator,
             a.denominator * b.denominator) for a, b in polygon]


def bounds(vertices, origin, ticks, start, end):
    """[(lo, hi)] integer ns from row start for every checkpoint, rounded outwards."""
    out = []
    for tick in ticks:
        t = tick - origin
        lo = min((an * t + bn) // d for an, bn, d in vertices)
        hi = max(-((-an * t - bn) // d) for an, bn, d in vertices)
        out.append((max(lo - SLACK_NS - ROUND_NS - start, 0),
                    min(hi + SLACK_NS + ROUND_NS, end + ROUND_NS) - start))
    return out


def diagnose_process(rows):
    """(fits, arms) of one process. rows: [{block, arm, start, end, elapsed_ns,
    ticks: {side: [...]}}] in execution order."""
    fits, maps = {}, {}
    for side in SIDES:
        try:
            origin, polygon = fit([(r["start"], r["end"], r["ticks"][side])
                                   for r in rows if side in r["ticks"]])
        except Unavailable as err:
            fits[side] = {"status": "unavailable", "reason": str(err)}
            continue
        maps[side] = origin, integer_vertices(polygon)
        fits[side] = {"status": "fitted", "min_ns_per_tick": float(min(a for a, _ in polygon)),
                      "max_ns_per_tick": float(max(a for a, _ in polygon)), "max_width_ns": 0}

    arms = {}
    for row in rows:
        if row["block"] < D.WARMUP_BLOCKS:
            continue
        full = row["elapsed_ns"] // BIN_NS
        found = {}
        for side in maps:
            if side not in row["ticks"]:
                continue
            origin, vertices = maps[side]
            spans = bounds(vertices, origin, row["ticks"][side], row["start"], row["end"])
            found[side] = P.progress_bins(spans, full, BIN_NS)
            fits[side]["max_width_ns"] = max(fits[side]["max_width_ns"],
                                             max(hi - lo for lo, hi in spans))
        active = [s for s in SIDES if s in row["ticks"]]
        arm = arms.setdefault(row["arm"], dict(
            {"rows": 0, "full": 0}, **{s: 0 if s in maps else None for s in active},
            **({"joint": 0 if len(maps) == 2 else None} if len(active) == 2 else {})))
        arm["rows"] += 1
        arm["full"] += full
        for side, bins in found.items():
            arm[side] += len(bins)
        if len(found) == 2:
            arm["joint"] += len(found["gfx"] & found["ptx"])
    return fits, arms


def control_qualified(arms):
    def qualifies(arm):
        return (arm["full"] > 0 and arm["joint"] == 0
                and all(arm[s] is not None and 10 * arm[s] >= 3 * arm["full"] for s in SIDES))

    return all(a in arms and qualifies(arms[a]) for a in SERIALS)


def load_process(outdir, name, restart, mode):
    """Rows of one collected process for diagnose_process."""
    rows = D.A._read_rows(outdir / (name + ".csv"))
    brackets = [tuple(map(int, line.split()[1:]))
                for line in (outdir / (name + ".stderr")).read_text().splitlines()
                if line.startswith("bracket ")]
    schedule = D.schedule(restart)
    if not len(rows) == len(brackets) == len(schedule):
        raise Unavailable("%d rows and %d brackets, expected %d"
                          % (len(rows), len(brackets), len(schedule)))
    previous = 0
    for row, request, (start, end) in zip(rows, schedule, brackets):
        D.check_row(row, mode, *request)
        if not previous <= start <= end or abs(end - start - row["elapsed_ns"]) > ROUND_NS:
            raise Unavailable("bracket disagrees with block %d %s" % request[:2])
        previous = end
        row["mode"] = mode
        row["start"], row["end"] = start, end
        row["ticks"] = {side: P.decode_clock(words, len(words) - 3 * P.CLOCK_RECORDS)[0]
                        for side, words in P.sides_of(row)}
    return rows


def diagnose(outdir):
    outdir = Path(outdir)
    status = json.loads((outdir / "status.json").read_text())
    routes = {}
    for process in status["processes"]:
        if process["mode"] != "clock" or process["restart"] is None:
            continue
        restart = process["restart"]
        result = {"restart": restart, "control_qualified": False}
        try:
            fits, arms = diagnose_process(load_process(outdir, process["name"], restart, "clock"))
        except (OSError, ValueError) as err:
            result["unavailable"] = str(err)
        else:
            result.update(fits=fits, arms=arms, control_qualified=control_qualified(arms))
        routes.setdefault(process["route"], {"restarts": []})["restarts"].append(result)
    for route in routes.values():
        route["restarts"].sort(key=lambda r: r["restart"])
        route["control_qualified"] = (
            [r["restart"] for r in route["restarts"]] == list(range(D.RESTARTS))
            and all(r["control_qualified"] for r in route["restarts"]))
    return {"study": status["study"], "assumption": ASSUMPTION, "bin_ns": BIN_NS,
            "slack_ns": SLACK_NS, "routes": routes}


def main():
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit("usage: python3 -B affine.py OUTDIR")
    text = json.dumps(diagnose(sys.argv[1]), indent=1)
    (Path(sys.argv[1]) / "affine.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
