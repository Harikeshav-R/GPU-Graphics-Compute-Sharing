#!/usr/bin/env python3
"""Field-by-field comparison of the independent E11 reduction with the primary summary.

usage: compare.py INDEPENDENT.json SUMMARY.json [-o RESULT.json]
Exit 1 on any mismatch. Fields only one side reports are listed, not compared.
"""
import argparse
import json
import math
import sys
from pathlib import Path


def compare(mine, primary):
    counts, mismatches = {}, []

    def check(kind, where, a, b):
        counts[kind] = counts.get(kind, 0) + 1
        same = math.isclose(a, b, rel_tol=1e-12) if isinstance(a, float) else a == b
        if not same:
            mismatches.append({"field": f"{where} {kind}", "independent": a, "primary": b})

    check("verdict", "run", mine["verdict"], primary["verdict"])
    check("cell_set", "run", sorted(mine["cells"]), sorted(primary["conditions"]))
    for cell, a in mine["cells"].items():
        b = primary["conditions"][cell]
        for key in ("gfx", "route"):
            check("identity", cell, a[key], b[key])
        check("label", cell, a["label"], b["verdict"])
        check("compressed_restarts", cell,
              sum(r["compresses"] for r in a["restarts"]), b["compressed_restarts"])
        check("restart_count", cell, len(a["restarts"]), len(b["restarts"]))
        for n, (x, y) in enumerate(zip(a["restarts"], b["restarts"])):
            where = f"{cell} restart{n}"
            check("restart_id", where, n, y["restart"])
            for arm, value in x["median_ns"].items():
                check("median_ns", f"{where} {arm}", value, y["medians_ns"][arm])
            check("C", where, x["C"], y["C"])
            check("Q", where, x["Q"], y["Q"])
            check("compresses", where, x["compresses"], y["compressed"])
            for arm in ("dual_gp", "dual_pg"):
                check("skew_ok_rows", f"{where} {arm}", x["skew_ok_rows"][arm], y["skew_ok_rows"][arm])
                check("max_skew_ns", f"{where} {arm}", x["max_skew_ns"][arm], y["max_skew_ns"][arm])
            check("skew_gate", where, x["skew_ok"], y["timing_valid"])
            check("solo_ratio", where, x["solo_ratio"], y["solo_larger_over_smaller"])
            check("balance_gate", where, x["solo_balanced"], y["solo_balanced"])

    gates = {"vk_routes": "vk_routes_1.10", "gl_routes": "gl_routes_1.10",
             "embedded_vk_gl": "embedded_vk_gl_1.25"}
    ratios = {"native_over_embedded_vk": ("B", "A"), "native_over_embedded_gl": ("D", "C"),
              "embedded_gl_over_vk": ("C", "A")}
    check("comparable", "run", all(all(v) for v in mine["comparability"].values()),
          primary["comparability"]["comparable"])
    check("restart_count", "comparability", 4, len(primary["comparability"]["restarts"]))
    for n, y in enumerate(primary["comparability"]["restarts"]):
        for theirs, ours in gates.items():
            check("comparability_gate", f"restart{n} {theirs}", mine["comparability"][ours][n], y[theirs])
        for name, (top, bottom) in ratios.items():
            for side in ("gfx", "ptx"):
                value = (mine["cells"][top]["restarts"][n]["median_ns"][side]
                         / mine["cells"][bottom]["restarts"][n]["median_ns"][side])
                check("cross_cell_ratio", f"restart{n} {name} {side}", value, y[name][side])

    return {"compared": sum(counts.values()), "compared_by_kind": counts,
            "mismatch_count": len(mismatches), "mismatches": mismatches,
            "independent_only": {
                "problems": mine["problems"], "anomalies": mine["anomalies"],
                "rows_replayed": mine["rows_replayed"], "words_replayed": mine["words_replayed"]},
            "primary_only": {k: primary[k] for k in ("why", "reasons", "anomalies", "scope")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("independent", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    result = compare(*(json.loads(p.read_text()) for p in (args.independent, args.summary)))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(1 if result["mismatch_count"] else 0)


if __name__ == "__main__":
    main()
