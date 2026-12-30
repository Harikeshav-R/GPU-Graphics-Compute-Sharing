#!/usr/bin/env python3
"""Driver tests against a fake ./host; no GPU. From research/domain/: python3 -m unittest test_run"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as D

# Answers every request with a correctly shaped row; $FAKE_FAULT breaks one behaviour.
FAKE_HOST = """#!%(python)s
import os, sys
mode, route = sys.argv[1:]
fault = os.environ.get("FAKE_FAULT", "")
rounds = %(rounds)r[mode]
print(%(header)r, flush=True)
for n, line in enumerate(sys.stdin):
    block, arm, seed = line.split()
    on = [lanes > 0 for lanes in %(arms)r[arm]]
    checked = [c * a for c, a in zip(%(checked)r[mode], on)]
    words = sum(w * a for w, a in zip(%(words)r[mode], on))
    if fault == "short" and n == 3:
        checked = [c - 1 if c else 0 for c in checked]
    print(block, arm, seed, rounds, rounds, 5, 0, checked[0], checked[1],
          ":".join(["7"] * words), sep=",", flush=True)
if fault == "exit":
    sys.exit(3)
"""
SNAPSHOT = {"exit": 0, "output": "fake"}


class DriverTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        for name in D.REQUIRED:
            Path(name).write_text(name)
        Path("host").write_text(FAKE_HOST % {
            "python": sys.executable, "rounds": D.ROUNDS, "header": D.A.HEADER,
            "arms": D.A.CHECKED, "checked": D.CHECKED, "words": D.WORDS})
        os.chmod("host", 0o755)
        patches = [mock.patch.object(D.R, "clocks", return_value=SNAPSHOT),
                   mock.patch.object(D.R, "command", return_value={"exit": 0, "output": ""}),
                   mock.patch.dict(os.environ, {"FAKE_FAULT": ""})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.out = Path("out")

    def status(self):
        return json.loads((self.out / "status.json").read_text())

    def test_collects_every_condition_in_rotated_order_on_shared_seeds(self):
        D.run(self.out, "e08")
        status = self.status()
        self.assertTrue(status["complete"])
        names = [p["name"] for p in status["processes"]]
        self.assertEqual(len(names), 17)
        self.assertEqual(names[0], "conditioning/base-compute")
        self.assertEqual(names[5:9], ["restart1/wide-native", "restart1/heavy-compute",
                                      "restart1/heavy-native", "restart1/wide-compute"])
        self.assertEqual([p["rows"] for p in status["processes"]], [12] + [48] * 16)

        def requests(name):
            lines = (self.out / (name + ".csv")).read_text().splitlines()[1:]
            return [tuple(line.split(",")[:3]) for line in lines]

        expected = [tuple(map(str, r)) for r in D.A.restart_schedule(1)[:48]]
        self.assertEqual(requests("restart1/wide-compute"), expected)
        self.assertEqual(requests("restart1/heavy-native"), expected)

    def test_e06b_is_the_e07_order_with_clock_after_a_base_conditioning(self):
        e07 = D.process_order("e07")
        self.assertEqual(D.process_order("e06b"),
                         e07[:1] + [(r, "clock", route) for r, _, route in e07[1:]])

    def assert_stops_at_first_process(self, fault, rows):
        os.environ["FAKE_FAULT"] = fault
        with self.assertRaises(SystemExit):
            D.run(self.out, "e06")
        status = self.status()
        self.assertFalse(status["complete"])
        self.assertIsNotNone(status["error"])
        self.assertEqual([p["rows"] for p in status["processes"]], [rows])
        self.assertEqual(len((self.out / "conditioning/base-compute.csv").read_text().splitlines()),
                         rows + 1)

    def test_unverified_output_stops_the_run_and_keeps_the_row(self):
        self.assert_stops_at_first_process("short", 4)

    def test_nonzero_host_exit_stops_the_run(self):
        self.assert_stops_at_first_process("exit", 12)

    def test_refuses_to_overwrite(self):
        self.out.mkdir()
        (self.out / "status.json").write_text("kept")
        with self.assertRaises(SystemExit):
            D.run(self.out, "e07")
        self.assertEqual((self.out / "status.json").read_text(), "kept")


if __name__ == "__main__":
    unittest.main()
