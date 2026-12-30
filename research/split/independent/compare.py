#!/usr/bin/env python3
"""Field-by-field comparison of the independent E12 reduction with the primary summary.
Written after collection, once the primary summary was authorized for reading.

usage: compare.py INDEPENDENT.json SUMMARY.json OUTDIR [-o RESULT.json]
OUTDIR is the raw output, used for the per-arm ranges the reduction does not retain.
Exit 1 on any mismatch. Fields only one side reports are listed, not compared.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True

import reduce as R

ARMS = R.E.ARMS
PAIRS = [(f"{a}/{b}", a, b) for a, b in R.COMPARISONS]


def measured(outdir, cell, restart):
    """{arm: [elapsed_ns]} of the measured blocks, read from the raw CSV."""
    lines = (outdir / f"restart{restart}/{cell}.csv").read_text().splitlines()[1:]
    rows = [dict(zip(R.E.HEADER, l.split(","))) for l in lines]
    return {a: [int(r["elapsed_ns"]) for r in rows if r["arm"] == a and int(r["block"]) >= R.E.WARMUP]
            for a in ARMS}


def compare(mine, primary, outdir):
    counts, mismatches = {}, []

    def check(kind, where, a, b):
        counts[kind] = counts.get(kind, 0) + 1
        same = math.isclose(a, b, rel_tol=1e-12) if isinstance(a, float) else a == b
        if not same:
            mismatches.append({"field": f"{where} {kind}", "independent": a, "primary": b})

    check("experiment", "run", mine["experiment"], primary["experiment"])
    check("verdict", "run", mine["verdict"], primary["verdict"])
    check("cell_set", "run", sorted(mine["cells"]), sorted(primary["conditions"]))
    check("idle_gl_cell_C", "run", mine["cells"]["C"]["label"], primary["idle_gl_cell_C"])
    raw = {}
    for cell, a in mine["cells"].items():
        b = primary["conditions"][cell]
        devices, ptx_owner, idle_gl = R.CELLS[cell]
        for key, value in (("devices", devices), ("gfx_owner", 0), ("ptx_owner", ptx_owner),
                           ("idle_gl", idle_gl)):
            check("topology", f"{cell} {key}", value, b[key])
        check("label", cell, a["label"], b["verdict"])
        check("compressed_restarts", cell,
              sum(r["compresses"] for r in a["restarts"]), b["compressed_restarts"])
        check("restart_count", cell, len(a["restarts"]), len(b["restarts"]))
        for n, (x, y) in enumerate(zip(a["restarts"], b["restarts"])):
            where = f"{cell} restart{n}"
            raw[cell, n] = measured(outdir, cell, n)
            check("restart_id", where, n, y["restart"])
            for arm in ARMS:
                check("median_ns", f"{where} {arm}", x["median_ns"][arm], y["medians_ns"][arm])
                check("raw_median_ns", f"{where} {arm}", median(raw[cell, n][arm]), y["medians_ns"][arm])
                check("range_ns", f"{where} {arm}",
                      [min(raw[cell, n][arm]), max(raw[cell, n][arm])], y["range_ns"][arm])
            check("C", where, x["C"], y["C"])
            check("Q", where, x["Q"], y["Q"])
            check("compresses", where, x["compresses"], y["compressed"])
            for arm in R.E.DUALS:
                check("skew_ok_rows", f"{where} {arm}", x["skew_ok_rows"][arm], y["skew_ok_rows"][arm])
                check("max_skew_ns", f"{where} {arm}", x["max_skew_ns"][arm], y["max_skew_ns"][arm])
            check("skew_gate", where, x["skew_ok"], y["timing_valid"])
            check("solo_ratio", where, x["solo_ratio"], y["solo_larger_over_smaller"])
            check("balance_gate", where, x["solo_balanced"], y["solo_balanced"])

    check("comparable", "run", all(all(v) for v in mine["comparability"].values()),
          primary["comparability"]["comparable"])
    check("restart_count", "comparability", R.E.RESTARTS, len(primary["comparability"]["restarts"]))
    for n, y in enumerate(primary["comparability"]["restarts"]):
        check("restart_id", f"comparability restart{n}", n, y["restart"])
        for name, top, bottom in PAIRS:
            check("comparability_gate", f"restart{n} {name}",
                  mine["comparability"][f"{top}_over_{bottom}_1.10"][n], y["within"][name])
            for arm in ARMS:
                value = (mine["cells"][top]["restarts"][n]["median_ns"][arm]
                         / mine["cells"][bottom]["restarts"][n]["median_ns"][arm])
                check("cross_cell_ratio", f"restart{n} {name} {arm}", value, y["ratios"][name][arm])

    return {"compared": sum(counts.values()), "compared_by_kind": counts,
            "mismatch_count": len(mismatches), "mismatches": mismatches,
            "independent_only": {k: mine[k] for k in (
                "problems", "anomalies", "rows_replayed", "words_replayed", "revision")},
            "primary_only": {k: primary[k] for k in (
                "why", "reasons", "anomalies", "exclusions", "counterhypotheses", "scope")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("independent", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.independent.read_text()),
                     json.loads(args.summary.read_text()), args.outdir)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")
    brief = {k: result[k] for k in ("compared", "compared_by_kind", "mismatch_count")}
    brief["mismatches"] = result["mismatches"][:20]
    print(json.dumps(brief, indent=1))
    sys.exit(1 if result["mismatch_count"] else 0)


if __name__ == "__main__":
    main()
