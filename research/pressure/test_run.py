#!/usr/bin/env python3
"""Driver tests against a fake ./host; no GPU. From research/pressure/: python3 -B -m unittest test_run"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("pressure_run", Path(__file__).with_name("run.py"))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

# Answers every request with a correctly shaped row. Calibration rows 0-1 take 1 ns and rows
# 2-6 spread around the level's time, so a lock that keeps rows 0-1 has a lower median.
# $FAKE_FAULT breaks one behaviour.
FAKE_HOST = """#!%(python)s
import os, sys
fault = os.environ.get("FAKE_FAULT", "")
print(%(header)r, flush=True)
for n, line in enumerate(sys.stdin):
    f = line.split()
    block, arm, width, blocks, path = int(f[0]), f[1], int(f[3]), int(f[4]), f[7]
    on = [lanes > 0 for lanes in %(arms)r[arm]]
    checked = [width * width * on[0], blocks * 256 * on[1]]
    elapsed = 6000000
    if block >= 200 and arm == "ptx":
        elapsed = {1: 1000, 16: 4000000, 256: 3000000, 1024: 900000000}[blocks]
    if block >= 200:
        elapsed = 1 if block < 202 else elapsed * (5, 3, 4, 2, 6)[block - 202] // 4
    ready = elapsed + (on[0] and path != "inline")
    if fault == "short" and n == 3:
        checked = [c - 1 if c else 0 for c in checked]
    print(*f, elapsed, 0, ready, *checked, ":".join(["7"] * (256 * sum(on))), sep=",", flush=True)
if fault == "exit":
    sys.exit(3)
"""


class DriverTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        root = Path(temp.name)
        (root / "pressure").mkdir()
        (root / "domain").mkdir()
        os.chdir(root / "pressure")
        for name in P.REQUIRED:
            Path(name).write_text(name)
        Path("host").write_text(FAKE_HOST % {
            "python": sys.executable, "header": P.HEADER, "arms": P.A.CHECKED})
        os.chmod("host", 0o755)
        patches = [mock.patch.object(P.R, "clocks", return_value={"exit": 0, "output": "fake"}),
                   mock.patch.object(P.R, "command", return_value={"exit": 0, "output": ""}),
                   mock.patch.dict(os.environ, {"FAKE_FAULT": ""})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.out = Path("out")

    def load(self, name):
        return json.loads((self.out / name).read_text())

    def rows(self, name):
        lines = (self.out / name).read_text().splitlines()[1:]
        return [P.parse_row(line) for line in lines]

    def test_locks_from_the_pilot_and_runs_every_cell_with_it(self):
        P.run(self.out, "e09")
        status = self.load("status.json")
        self.assertTrue(status["complete"], status["error"])
        self.assertEqual([p["name"] for p in status["processes"]],
                         ["pilot", "restart0", "restart1", "restart2", "restart3"])
        lock = self.load("lock.json")
        self.assertEqual(lock["gfx_rounds"], {"64": 131072, "256": 32768})
        self.assertEqual(lock["ptx_rounds"], {"1": 1048576, "16": 196608, "256": 131072})

        rows = self.rows("restart1.csv")[P.CONDITIONING_ROWS:]
        self.assertEqual(len(rows), P.BLOCKS * 20 * 6)
        block = [r for r in rows if r["block"] in (3, 11)]
        self.assertEqual(len({(r["block"], r["arm"], r["width"], r["blocks"], r["path"])
                              for r in block}), 120)
        for r in block:
            rounds = (65536, 65536) if r["block"] == 11 else (
                lock["gfx_rounds"][str(r["width"])], lock["ptx_rounds"][str(r["blocks"])])
            self.assertEqual((r["gfx_rounds"], r["ptx_rounds"]), rounds)
        # one seed per (restart, block, arm), whatever the cell
        self.assertEqual(len({(r["arm"], r["seed"]) for r in block}), 6)

    def test_e09b_runs_each_width_with_and_without_shared_memory(self):
        P.run(self.out, "e09b")
        self.assertTrue(self.load("status.json")["complete"])
        self.assertEqual(self.load("lock.json")["ptx_rounds"], {"1024": 4096})
        rows = self.rows("restart0.csv")[P.CONDITIONING_ROWS:]
        self.assertEqual({(r["width"], r["shared"]) for r in rows},
                         {(64, 0), (64, 49152), (256, 0), (256, 49152)})

    def assert_stops_in_pilot(self, fault, rows):
        os.environ["FAKE_FAULT"] = fault
        with self.assertRaises(SystemExit):
            P.run(self.out, "e09b")
        status = self.load("status.json")
        self.assertFalse(status["complete"])
        self.assertEqual([p["rows"] for p in status["processes"]], [rows])
        self.assertEqual(len(self.rows("pilot.csv")), rows)

    def test_unverified_output_stops_the_run_and_keeps_the_row(self):
        self.assert_stops_in_pilot("short", 4)

    def test_nonzero_host_exit_stops_before_any_restart(self):
        self.assert_stops_in_pilot("exit", P.CONDITIONING_ROWS + 3 * P.CALIBRATION_ROWS)

    def test_refuses_to_overwrite(self):
        self.out.mkdir()
        (self.out / "status.json").write_text("kept")
        with self.assertRaises(SystemExit):
            P.run(self.out, "e09")
        self.assertEqual((self.out / "status.json").read_text(), "kept")


if __name__ == "__main__":
    unittest.main()
