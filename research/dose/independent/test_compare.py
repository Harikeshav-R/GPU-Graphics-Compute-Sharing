#!/usr/bin/env python3
"""Negatives of compare.py's cross-job identity gate on tampered copies of the collected
status.json and provenance.json. python3 -B test_compare.py"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = ("e10-a-attempt1", "e10-b-attempt1")


class IdentityGateTest(unittest.TestCase):
    def setUp(self):
        self.data = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.data)
        for job in JOBS:
            (self.data / job / "out").mkdir(parents=True)
            for name in ("status.json", "provenance.json"):
                shutil.copy(HERE.parent / "data" / job / "out" / name, self.data / job / "out")

    def gate(self, job=None, name=None, tamper=None):
        if tamper:
            path = self.data / job / "out" / name
            content = json.loads(path.read_text())
            tamper(content)
            path.write_text(json.dumps(content))
        out = self.data / "compare.json"
        done = subprocess.run([sys.executable, "-B", str(HERE / "compare.py"), str(self.data),
                               str(out)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return done.returncode, json.loads(out.read_text())["gate"] if out.exists() else None

    def rejected(self, *tamper):
        code, gate = self.gate(*tamper)
        self.assertEqual(code, 1)
        self.assertFalse(gate["passed"])
        self.assertTrue(gate["problems"])

    def test_collected_data_is_accepted(self):
        out = self.data / "compare.json"
        done = subprocess.run([sys.executable, "-B", str(HERE / "compare.py"),
                               str(HERE.parent / "data"), str(out)], stdout=subprocess.DEVNULL)
        result = json.loads(out.read_text())
        self.assertEqual((done.returncode, result["gate"]["passed"], result["discrepancies"]),
                         (0, True, []))

    def test_probe_driver_differs_from_timing(self):
        def tamper(status):
            record = status["processes"][-1]
            self.assertEqual(record["name"], "probe")
            record["clocks_after"]["output"] = record["clocks_after"]["output"].replace(
                "580.95.05", "999.00.00")

        self.rejected(JOBS[0], "status.json", tamper)

    def test_missing_probe_snapshot(self):
        self.rejected(JOBS[1], "status.json",
                      lambda s: s["processes"][-1].pop("clocks_before"))

    def test_timing_hash_differs_between_jobs(self):
        self.rejected(JOBS[1], "provenance.json",
                      lambda p: p["sha256"].update({"wide.ptx": "0" * 64}))

    def test_timing_hash_missing(self):
        self.rejected(JOBS[0], "provenance.json", lambda p: p["sha256"].pop("host"))

    def test_probe_hash_difference_is_not_a_timing_failure(self):
        path = self.data / JOBS[1] / "out" / "provenance.json"
        content = json.loads(path.read_text())
        content["sha256"]["probe"] = "0" * 64
        path.write_text(json.dumps(content))
        sys.path.insert(0, str(HERE))
        self.addCleanup(sys.path.remove, str(HERE))
        from compare import identity_gate
        gate = identity_gate(self.data)
        self.assertTrue(gate["passed"], gate["problems"])
        self.assertEqual(gate["snapshots"], 20)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    unittest.main()
