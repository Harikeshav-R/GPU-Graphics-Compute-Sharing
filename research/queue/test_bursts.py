"""GPU-free tests for bursts.py. Run: python3 -m unittest test_bursts"""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import analyze as A
import bursts as B
import compare as C
import run as R
from test_compare import CLOCKS, FAKE_HOST, MS, NATIVE_TIMES, TIMES, patched

SMALL = (16, 16)
US = 1000
# test_compare's host at a hundredth of its times, so rows fit under the turnover threshold
FAST_HOST = FAKE_HOST
for times in (NATIVE_TIMES, TIMES):
    FAST_HOST = FAST_HOST.replace(repr(times), repr({arm: ns // 100 for arm, ns in times.items()}))


def run_in(build, out):
    old = os.getcwd()
    os.chdir(build)
    try:
        with mock.patch.object(R, "clocks", return_value=CLOCKS), \
                mock.patch.object(B, "ROUNDS", SMALL):
            B.run(out)
    finally:
        os.chdir(old)


def analyze(out):
    with mock.patch.object(B, "ROUNDS", SMALL):
        return B.analyze(out)["backends"]


def rehash(out, name, key, path):
    status = json.loads((out / "status.json").read_text())
    for record in status["processes"]:
        if record["name"] == name:
            record[key + "_sha256"] = C.sha256(path)
    (out / "status.json").write_text(json.dumps(status))


def edit_rows(out, name, change):
    """Apply change(index, fields) to every CSV row and re-record the hash."""
    path = out / (name + ".csv")
    header, *rows = path.read_text().splitlines()
    rows = [f.split(",") for f in rows]
    for i, fields in enumerate(rows):
        change(i, fields)
    path.write_text("\n".join([header] + [",".join(f) for f in rows]) + "\n")
    rehash(out, name, "csv", path)


def set_bursts(out, name, duration):
    """Rewrite one sidecar: each burst spans duration(block, arm) ns, each bracket holds its row."""
    path = out / (name + ".timing.csv")
    header, *rows = path.read_text().splitlines()
    elapsed = [int(line.split(",")[5])
               for line in (out / (name + ".csv")).read_text().splitlines()[1:]]
    lines = [header]
    for i, (row, ns) in enumerate(zip(rows, elapsed)):
        index, block, arm = row.split(",")[:3]
        bracket = ns + 10 * US
        if i < B.BURST_ROWS:
            span = duration(int(block), arm)
            start = (i // B.K + 1) * 10 ** 12
            k = i % B.K
            before = start + (span - bracket if k == B.K - 1 else k * (span // B.K))
        else:
            before = 10 ** 15 + i * 10 ** 9
        lines.append("%s,%s,%s,%d,%d" % (index, block, arm, before, before + bracket))
    path.write_text("\n".join(lines) + "\n")
    rehash(out, name, "timing", path)


class Seeds(unittest.TestCase):
    def test_next_seed_mixes_only_the_active_outputs(self):
        lanes = [7] + [99] * 31  # only PTX lane 0 enters
        for arm, words, want in (("gfx", [5], 0x9e37797c), ("ptx", lanes, 0x9e37797e),
                                 ("dual_pg", [5] + lanes, 0x9e37797b)):
            with self.subTest(arm=arm):
                self.assertEqual(B.next_seed({"seed": 0x80000001, "arm": arm, "words": words}), want)


class Collected(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = patched(FAST_HOST)
        cls.good = cls.build / "out"
        run_in(cls.build, cls.good)
        # the fake host's times are invented, so give it brackets that could have held them
        for restart, backend in B.process_order():
            set_bursts(cls.good, C.process_name(restart, backend), lambda block, arm: 5 * MS)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.build)

    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.out)
        shutil.copytree(self.good, self.out, dirs_exist_ok=True)

    def assert_inconclusive(self, backend, text):
        result = analyze(self.out)
        self.assertEqual(set(result[backend]["status"].values()), {"Inconclusive"})
        self.assertEqual(set(result[backend]["restarts_meeting"].values()), {None})
        self.assertTrue(any(text in r for r in result[backend]["reasons"]),
                        result[backend]["reasons"])
        return result

    def test_paired_dependent_chains_and_separate_criteria(self):
        status = json.loads((self.out / "status.json").read_text())
        self.assertEqual([p["name"] for p in status["processes"]][:4],
                         ["embedded/restart0", "native/restart0",
                          "native/restart1", "embedded/restart1"])
        for r in range(A.RESTARTS):
            sent = [[line.split(",")[:3] for line in
                     (self.out / b / ("restart%d.csv" % r)).read_text().splitlines()[1:]]
                    for b in C.BACKENDS]
            self.assertEqual(sent[0], sent[1])
            self.assertEqual([int(sent[0][i][2]) for i in range(0, B.BURST_ROWS, B.K)],
                             [seed for _, _, seed in B.bursts(r)])
            self.assertEqual(sent[0][B.BURST_ROWS:],
                             [["8", ("gfx", "ptx")[i % 2], str(i + 1)] for i in range(12)])
            self.assertGreater(len({s[2] for s in sent[0][:B.K]}), B.K // 2)
        result = analyze(self.out)
        self.assertEqual([result[b]["reasons"] for b in C.BACKENDS], [[], []])
        self.assertEqual(result["embedded"]["restarts_meeting"],
                         {"turnover": 5, "compression": 5, "both": 5})
        self.assertEqual(result["native"]["restarts_meeting"],
                         {"turnover": 5, "compression": 0, "both": 0})

    def test_turnover_is_strict_in_each_order_over_measured_bursts(self):
        limit = (B.K - 1) * B.TURNOVER_NS
        slow_warmups = lambda block, arm: 900 * MS if block < B.WARMUP_BLOCKS else limit - 1
        set_bursts(self.out, "embedded/restart0", slow_warmups)
        set_bursts(self.out, "embedded/restart1",
                   lambda block, arm: limit if arm == "dual_pg" else 5 * MS)
        # three of six slow bursts put the median between the two halves, above the limit
        set_bursts(self.out, "embedded/restart2",
                   lambda block, arm: 50 * MS if block >= 5 else 5 * MS)
        result = analyze(self.out)["embedded"]
        self.assertEqual(result["restarts_meeting"], {"turnover": 3, "compression": 5, "both": 3})
        self.assertEqual([p["turnover"] for p in result["processes"]],
                         [True, False, False, True, True])
        self.assertEqual(result["processes"][1]["interval_ns"]["dual_pg"], B.TURNOVER_NS)
        self.assertFalse(result["every_restart"]["turnover"])

    def test_tiny_rows_only_feed_the_overhead_sensitivity(self):
        def tiny(ns):
            def change(i, f):
                if i >= B.BURST_ROWS:
                    f[5] = str(ns)
            return change

        # dual 120 us against 0.8 * (100 + 100 - 2 * tiny) us
        for ns, want in ((25 * US, True), (25 * US + 1, False)):
            edit_rows(self.out, "embedded/restart0", tiny(ns))
            result = analyze(self.out)["embedded"]
            self.assertEqual(result["processes"][0]["compression_overhead_sensitivity"], want)
            self.assertEqual(result["restarts_meeting"]["compression"], 5)

    def test_skew_gate_voids_compression_but_not_turnover(self):
        def skewed(count):
            left = [count]

            def change(i, f):
                if f[1] == "dual_gp" and int(f[0]) >= B.WARMUP_BLOCKS and left[0]:
                    left[0] -= 1
                    f[6] = str(10 * US)  # exactly 10% of the 100 us solo: not below
            return change

        edit_rows(self.out, "native/restart2", skewed(3))
        result = analyze(self.out)["native"]
        self.assertEqual(result["status"]["compression"], "Valid")
        self.assertEqual(result["processes"][2]["skew"]["dual_gp"]["rows_over_limit"], 3)
        edit_rows(self.out, "native/restart2", skewed(4))
        result = analyze(self.out)
        self.assertEqual(result["native"]["status"],
                         {"turnover": "Valid", "compression": "Inconclusive",
                          "both": "Inconclusive"})
        self.assertEqual(result["native"]["restarts_meeting"],
                         {"turnover": 5, "compression": None, "both": None})
        self.assertIn("4 of 72 rows", result["native"]["skew_reasons"][0])
        self.assertEqual(set(result["embedded"]["status"].values()), {"Valid"})

    def test_wrong_output_word(self):
        def corrupt(i, f):
            if i == B.K - 1:  # last row of a warm-up burst: no later seed depends on it
                f[9] = ":".join([str(int(f[9].split(":")[0]) ^ 1)] + f[9].split(":")[1:])
        edit_rows(self.out, "embedded/restart3", corrupt)
        self.assert_inconclusive("embedded", "wrong output words")

    def test_seed_not_derived_from_previous_outputs(self):
        edit_rows(self.out, "native/restart4",
                  lambda i, f: f.__setitem__(2, str(int(f[2]) ^ 1)) if i == 1 else None)
        self.assert_inconclusive("native", "does not match schedule")

    def test_bracket_holds_elapsed_which_holds_skew(self):
        name = "native/restart0"
        path = self.out / (name + ".timing.csv")
        good = path.read_text().splitlines()

        def bracket(extra):
            """Make row 0's bracket its elapsed time plus extra ns."""
            elapsed = int((self.out / (name + ".csv")).read_text().splitlines()[1].split(",")[5])
            fields = good[1].split(",")
            fields[4] = str(int(fields[3]) + elapsed + extra)
            path.write_text("\n".join(good[:1] + [",".join(fields)] + good[2:]) + "\n")
            rehash(self.out, name, "timing", path)

        bracket(0)
        self.assertEqual(analyze(self.out)["native"]["reasons"], [])
        bracket(-1)
        self.assert_inconclusive("native", "does not nest")
        bracket(0)
        edit_rows(self.out, name, lambda i, f: f.__setitem__(6, str(int(f[5]) + 1))
                  if f[1] == "dual_gp" else None)
        self.assert_inconclusive("native", "does not nest")

    def test_sidecar_must_be_intact_and_monotonic(self):
        path = self.out / "native" / "restart0.timing.csv"
        lines = path.read_text().splitlines()
        overlapped = lines[2].split(",")
        overlapped[3] = lines[1].split(",")[3]  # sent before the previous row was read
        for text, want in ((lines[:-1], "timing rows"),
                           (lines[:2] + [",".join(overlapped)] + lines[3:], "not monotonic")):
            with self.subTest(want=want):
                path.write_text("\n".join(text) + "\n")
                self.assert_inconclusive("native", "timing.csv changed")
                rehash(self.out, "native/restart0", "timing", path)
                self.assert_inconclusive("native", want)


class Failures(unittest.TestCase):
    def test_first_failure_stops_the_run_and_keeps_partial_data(self):
        build = patched(FAKE_HOST.replace(
            "for line in sys.stdin:\n",
            "for n, line in enumerate(sys.stdin):\n    if native and n == 3: sys.exit(2)\n"))
        self.addCleanup(shutil.rmtree, build)
        out = build / "out"
        with self.assertRaises(SystemExit):
            run_in(build, out)
        status = json.loads((out / "status.json").read_text())
        self.assertEqual([p["name"] for p in status["processes"]],
                         ["embedded/restart0", "native/restart0"])
        self.assertEqual(len((out / "native/restart0.csv").read_text().splitlines()), 4)
        self.assertEqual(len((out / "native/restart0.timing.csv").read_text().splitlines()), 5)
        self.assertEqual({s for v in analyze(out).values() for s in v["status"].values()},
                         {"Inconclusive"})


if __name__ == "__main__":
    unittest.main()
