#!/usr/bin/env python3
"""Synthetic checks of the affine diagnostic. Usage: python3 -B test_affine.py"""
import unittest

import affine as F

MS = 1000000
# host ns = a*tick + b: unrelated rate and epoch per side
CLOCKS = {"gfx": (1.0, -7 * 10**12), "ptx": (0.5, 3 * 10**12)}


def row(arm, start, windows, block=2):
    """windows: {side: (from, to)} ns after row start, sampled by 257 checkpoints."""
    elapsed = max(to for _, to in windows.values())
    ticks = {}
    for side, (begin, to) in windows.items():
        a, b = CLOCKS[side]
        ticks[side] = [round((start + begin + (to - begin) * i // 256 - b) / a)
                       for i in range(257)]
    return {"block": block, "arm": arm, "start": start, "end": start + elapsed,
            "elapsed_ns": elapsed, "ticks": ticks}


def process():
    first, second, both = (0, 12 * MS), (12 * MS, 24 * MS), (0, 12 * MS)
    plan = [("gfx", {"gfx": first}), ("ptx", {"ptx": first}),
            ("gp", {"gfx": first, "ptx": second}), ("pg", {"ptx": first, "gfx": second}),
            ("dual_gp", {"gfx": both, "ptx": both})]
    return [row(arm, 30 * MS * i, windows) for i, (arm, windows) in enumerate(plan)]


class AffineTest(unittest.TestCase):
    def test_serial_is_covered_and_never_joint(self):
        fits, arms = F.diagnose_process(process())
        self.assertEqual([fits[s]["status"] for s in F.SIDES], ["fitted"] * 2)
        for arm in F.SERIALS:
            self.assertEqual(arms[arm]["joint"], 0)
            self.assertEqual(arms[arm]["full"], 12)
        self.assertTrue(F.control_qualified(arms))

    def test_overlap_is_joint(self):
        _, arms = F.diagnose_process(process())
        dual = arms["dual_gp"]
        self.assertEqual(dual["full"], 6)
        self.assertGreaterEqual(dual["joint"], 5)

    def test_bounds_contain_truth_despite_warmup_only_constraints(self):
        rows = process()
        for r in rows[:-1]:
            r["block"] = 0
        _, arms = F.diagnose_process(rows)
        self.assertEqual(list(arms), ["dual_gp"])
        dual = rows[-1]
        for side in F.SIDES:
            origin, polygon = F.fit([(r["start"], r["end"], r["ticks"][side])
                                     for r in rows if side in r["ticks"]])
            spans = F.bounds(F.integer_vertices(polygon), origin, dual["ticks"][side],
                             dual["start"], dual["end"])
            a, b = CLOCKS[side]
            for tick, (lo, hi) in zip(dual["ticks"][side], spans):
                truth = a * tick + b - dual["start"]
                self.assertTrue(lo <= truth <= hi, (side, lo, truth, hi))

    def test_infeasible_clock_is_unavailable(self):
        rows = process()
        # gfx advances one tick across the 18 ms host gap before the gp row
        jump = rows[0]["ticks"]["gfx"][-1] + 1 - rows[2]["ticks"]["gfx"][0]
        for r in rows[2:]:
            r["ticks"]["gfx"] = [t + jump for t in r["ticks"]["gfx"]]
        fits, arms = F.diagnose_process(rows)
        self.assertEqual(fits["gfx"], {"status": "unavailable",
                                       "reason": "no feasible map with a > 0"})
        self.assertEqual(fits["ptx"]["status"], "fitted")
        self.assertIsNone(arms["dual_gp"]["joint"])
        self.assertFalse(F.control_qualified(arms))

    def test_clock_restarting_across_rows_is_unavailable(self):
        rows = process()
        rows[2]["ticks"]["ptx"] = rows[1]["ticks"]["ptx"]
        fits, _ = F.diagnose_process(rows)
        self.assertEqual(fits["ptx"]["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
