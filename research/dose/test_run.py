#!/usr/bin/env python3
"""E10 driver tests against fake binaries; no GPU. From research/dose/:
python3 -B -m unittest test_run"""
import collections
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("dose_run", Path(__file__).with_name("run.py"))
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

# Answers every request with a correctly shaped row. $FAKE_FAULT="NAME:N" makes the binary
# NAME return unchecked outputs on its Nth request.
FAKE = """#!%(python)s
import os, sys
fault = os.environ.get("FAKE_FAULT", "").split(":")
print(%(header)r, flush=True)
for n, line in enumerate(sys.stdin):
    f = line.split()
    arm, width, blocks, path = f[1], int(f[3]), int(f[4]), f[7]
    on = [lanes > 0 for lanes in %(arms)r[arm]]
    checked = [width * width * on[0], blocks * 256 * on[1]]
    if fault[0] == os.path.basename(sys.argv[0]) and n == int(fault[1]):
        checked = [0, 0]
    ready = 6000000 + (on[0] and path != "inline")
    print(*f, 6000000, 0, ready, *checked, ":".join(["7"] * (256 * sum(on))), sep=",", flush=True)
"""


class ScheduleTest(unittest.TestCase):
    def test_measured_pairs_are_balanced_adjacent_and_share_their_seed(self):
        for job in (0, 1):
            rows = E.restart_schedule(job, 2)
            head = rows[:E.CONDITIONING_ROWS]
            self.assertEqual([r["shared"] for r in head], [0, 49152] * 12)
            body = rows[E.CONDITIONING_ROWS:]
            orders = collections.Counter()
            for first, second in zip(body[::2], body[1::2]):
                for name in ("cycle", "pair", "arm", "seed", "contrast", "order", "phase"):
                    self.assertEqual(first[name], second[name])
                doses = [first["shared"], second["shared"]]
                if first["order"] == "control_first":
                    doses.reverse()
                self.assertEqual(doses, [first["contrast"], 0])
                orders[first["phase"], first["contrast"], first["arm"], first["order"]] += 1
            self.assertEqual(len(orders), 2 * 3 * 6 * 2)
            for (phase, _, _, _), count in orders.items():
                self.assertEqual(count, 4 if phase == "measured" else 1)

    def test_processes_and_jobs_draw_different_schedules(self):
        seeds = [tuple(r["seed"] for r in E.restart_schedule(j, r))
                 for j in (0, 1) for r in range(E.RESTARTS)]
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertEqual(E.restart_schedule(1, 3), E.restart_schedule(1, 3))


class DriverTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        root = Path(temp.name)
        (root / "dose").mkdir()
        (root / "domain").mkdir()
        os.chdir(root / "dose")
        for name in E.REQUIRED:
            Path(name).write_text(name)
        for name in ("host", "probe"):
            Path(name).write_text(FAKE % {
                "python": sys.executable, "header": E.P.HEADER, "arms": E.A.CHECKED})
            os.chmod(name, 0o755)
        patches = [mock.patch.object(E.R, "clocks", return_value={"exit": 0, "output": "fake"}),
                   mock.patch.object(E.R, "command", return_value={"exit": 0, "output": ""}),
                   mock.patch.dict(os.environ, {"FAKE_FAULT": ""})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.out = Path("out")

    def status(self):
        return json.loads((self.out / "status.json").read_text())

    def data_rows(self, name):
        return (self.out / name).read_text().splitlines()[1:]

    def test_complete_job_logs_every_request_in_host_order(self):
        E.run(self.out, "B")
        status = self.status()
        self.assertTrue(status["complete"], status["error"])
        self.assertTrue(status["probe"]["complete"], status["probe"]["error"])
        self.assertEqual([p["name"] for p in status["processes"]],
                         ["restart0", "restart1", "restart2", "restart3", "probe"])
        plan = json.loads((self.out / "schedule.json").read_text())
        rows = plan["restarts"][3]["rows"]
        self.assertEqual(rows, E.restart_schedule(1, 3))
        answered = [E.P.parse_row(line) for line in self.data_rows("restart3.csv")]
        self.assertEqual([tuple(a[n] for n in E.P.REQUEST) for a in answered],
                         [E.request(r) for r in rows])
        log = [line.split(",") for line in self.data_rows("restart3.log.csv")]
        self.assertEqual([int(f[0]) for f in log], list(range(len(rows))))
        self.assertTrue(all(int(f[-2]) <= int(f[-1]) for f in log))

    def test_restart_failure_stops_the_job_and_keeps_the_failed_request(self):
        os.environ["FAKE_FAULT"] = "host:30"
        with self.assertRaises(SystemExit):
            E.run(self.out, "A")
        status = self.status()
        self.assertFalse(status["complete"])
        self.assertEqual([p["name"] for p in status["processes"]], ["restart0"])
        self.assertEqual(len(self.data_rows("restart0.csv")), 31)
        self.assertTrue(self.data_rows("restart0.log.csv")[-1].endswith(","))

    def test_probe_failure_leaves_the_restarts_complete(self):
        os.environ["FAKE_FAULT"] = "probe:1"
        E.run(self.out, "A")
        status = self.status()
        self.assertTrue(status["complete"])
        self.assertFalse(status["probe"]["complete"])
        self.assertTrue(status["probe"]["error"])


if __name__ == "__main__":
    unittest.main()
