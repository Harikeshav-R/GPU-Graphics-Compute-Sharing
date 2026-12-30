#!/usr/bin/env python3
"""Driver tests against a fake ./host; no GPU. From research/split/: python3 -m unittest test_run"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as S

REV = "0123456789abcdef0123456789abcdef01234567"
# Answers every request with a correctly shaped row; $FAKE_FAULT "cell:kind" breaks one cell.
FAKE_HOST = """#!%(python)s
import os, sys
(cell,) = sys.argv[1:]
faulty, _, fault = os.environ.get("FAKE_FAULT", "").partition(":")
if cell != faulty:
    fault = ""
print(%(header)r, flush=True)
for n, line in enumerate(sys.stdin):
    block, arm, seed = line.split()
    on = [lanes > 0 for lanes in %(arms)r[arm]]
    checked = [c * a for c, a in zip(%(checked)r, on)]
    words = sum(w * a for w, a in zip(%(words)r, on))
    if fault == "short" and n == 3:
        checked = [c - 1 if c else 0 for c in checked]
    print(block, arm, seed, %(rounds)d, %(rounds)d, 5, 0, checked[0], checked[1],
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
        host = Path("host")
        host.write_text(FAKE_HOST % {
            "python": sys.executable, "header": S.A.HEADER, "arms": S.A.CHECKED,
            "checked": S.D.CHECKED["base"], "words": S.D.WORDS["base"],
            "rounds": S.D.ROUNDS["base"]})
        host.chmod(0o755)
        for name in S.REQUIRED[1:]:
            Path(name).write_text(name)
        self.revision = Path("base-revision").resolve()
        self.revision.write_text(REV + "\n")
        for patcher in (mock.patch.dict(os.environ),
                        mock.patch.object(S, "REVISION", self.revision),
                        mock.patch.object(S.R, "clocks", return_value=SNAPSHOT),
                        mock.patch.object(S.R, "command", return_value=SNAPSHOT)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.out = Path("out")

    def status(self):
        return json.loads((self.out / "status.json").read_text())

    def requests(self, name):
        lines = (self.out / (name + ".csv")).read_text().splitlines()[1:]
        return [tuple(line.split(",")[:3]) for line in lines]

    def test_williams_order_and_shared_seeds_within_a_restart(self):
        S.run(self.out)
        status = self.status()
        self.assertTrue(status["complete"], status["error"])
        processes = status["processes"]
        self.assertEqual(["".join(p["cell"] for p in processes[i:i + 4]) for i in range(0, 16, 4)],
                         ["ABDC", "BCAD", "CDBA", "DACB"])
        self.assertEqual(processes[1]["argv"], ["./host", "B"])
        seeds = set()
        for restart in range(4):
            expected = [tuple(str(v) for v in row) for row in S.D.schedule(restart)]
            self.assertEqual(len(expected), 48)
            for cell in "ABCD":
                self.assertEqual(self.requests(S.process_name(restart, cell)), expected)
            seeds.add(tuple(row[2] for row in expected))
        self.assertEqual(len(seeds), 4)
        provenance = json.loads((self.out / "provenance.json").read_text())
        self.assertEqual(provenance["revision"], REV)

    def assert_stops_in_second_process(self, fault, rows):
        os.environ["FAKE_FAULT"] = "B:" + fault
        with self.assertRaises(SystemExit):
            S.run(self.out)
        status = self.status()
        self.assertFalse(status["complete"])
        self.assertIsNotNone(status["error"])
        self.assertEqual([p["name"] for p in status["processes"]], ["restart0/A", "restart0/B"])
        self.assertEqual(status["processes"][-1]["rows"], rows)
        self.assertEqual(len(self.requests("restart0/B")), rows)  # offending row kept

    def test_unverified_output_stops_without_retry(self):
        self.assert_stops_in_second_process("short", 4)

    def test_nonzero_host_exit_stops_without_retry(self):
        self.assert_stops_in_second_process("exit", 48)

    def test_unstaged_revision_stops_before_any_host(self):
        self.revision.write_text("HEAD\n")
        with self.assertRaises(SystemExit):
            S.run(self.out)
        self.assertEqual(self.status()["processes"], [])

    def test_refuses_to_overwrite(self):
        self.out.mkdir()
        (self.out / "status.json").write_text("kept")
        with self.assertRaises(SystemExit):
            S.run(self.out)
        self.assertEqual((self.out / "status.json").read_text(), "kept")


if __name__ == "__main__":
    unittest.main()
