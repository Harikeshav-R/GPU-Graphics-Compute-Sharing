#!/usr/bin/env python3
"""E13a harness tests. No GPU, no allocation: inventories are injected."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import run


def device(status="pass", identity=True, **evidence):
    return {"status": status, "reason": "r-" + status, "identity_verified": identity,
            "evidence": evidence or {"allocation": {"job_gpus": 1}}}


def libs(status="pass", **evidence):
    return {"status": status, "reason": "r-" + status,
            "evidence": evidence or {"components": {}}}


NO_MESA = {"status": "listed", "mesa_or_zink": [], "related": []}


class Decide(unittest.TestCase):
    def decision(self, dev, lib, modules=NO_MESA):
        out = run.combine(lambda: dev, lambda: lib, lambda: modules)
        self.assertEqual(out["e13b_enabled"], out["decision"] == "pass")
        return out["decision"]

    def test_only_both_passing_enables_e13b(self):
        self.assertEqual(self.decision(device(), libs()), "pass")
        self.assertEqual(self.decision(device(), libs("inconclusive")), "inconclusive")
        self.assertEqual(self.decision(device("inconclusive"), libs()), "inconclusive")

    def test_unverified_identity_overrides_any_negative(self):
        self.assertEqual(self.decision(device("missing", False), libs("missing")),
                         "inconclusive")
        self.assertEqual(self.decision(device("pass", False), libs()), "inconclusive")

    def test_absent_and_inaccessible_stay_distinct(self):
        self.assertEqual(self.decision(device("missing"), libs()), "missing")
        self.assertEqual(self.decision(device("denied"), libs()), "denied")
        self.assertEqual(self.decision(device(), libs("missing")), "missing")

    def test_missing_libraries_need_a_module_listing_without_mesa(self):
        for modules in ({"status": "listed", "mesa_or_zink": ["mesa/1"], "related": []},
                        {"status": "unavailable", "mesa_or_zink": [], "related": []}):
            out = run.combine(lambda: device(), lambda: libs("missing"), lambda: modules)
            self.assertEqual(out["decision"], "inconclusive")
            self.assertEqual(out["libraries"]["status"], "missing")  # raw kept


class FailClosed(unittest.TestCase):
    def test_a_raising_inventory_keeps_the_other_and_hides_the_message(self):
        def boom():
            raise PermissionError("/users/someone/secret")
        out = run.combine(boom, lambda: libs(), lambda: NO_MESA)
        self.assertEqual(out["decision"], "inconclusive")
        self.assertEqual(out["device"]["reason"], "discover-raised")
        self.assertEqual(out["device"]["error_type"], "PermissionError")
        self.assertEqual(out["libraries"]["status"], "pass")
        self.assertNotIn("someone", json.dumps(out))

    def test_malformed_inventories_never_pass(self):
        no_evidence = dict(libs(), evidence={})
        no_identity = device()
        del no_identity["identity_verified"]
        for dev, lib in ((no_identity, libs()), (device(), no_evidence), (None, libs()),
                         (device(), libs("denied")), (device(), libs(x=object()))):
            out = run.combine(lambda: dev, lambda: lib, lambda: NO_MESA)
            self.assertEqual(out["decision"], "inconclusive")

    def test_identifiers_withhold_the_whole_inventory(self):
        leaks = ["GPU-0f0e0d0c-1111-2222-3333-444455556666",
                 "0f0e0d0c-1111-2222-3333-444455556666", "00000000:CA:00.0", "0000:ca:00.0",
                 "/users/ABC1234/x", "/fs/ess/P", "a0001.ten.osc.edu"]
        for leak in leaks:
            out = run.combine(lambda: device(x=leak), lambda: libs(), lambda: NO_MESA)
            self.assertNotIn(leak, json.dumps(out), leak)
            self.assertEqual(out["device"]["reason"], "identifier-withheld", leak)
            self.assertEqual(out["decision"], "inconclusive")

    def test_job_identifiers_from_the_environment_are_withheld(self):
        with mock.patch.dict(os.environ, {"SLURM_JOB_ACCOUNT": "pqr9876"}):
            out = run.combine(lambda: device(), lambda: libs(x="pqr9876"), lambda: NO_MESA)
        self.assertEqual(out["libraries"]["reason"], "identifier-withheld")
        self.assertNotIn("pqr9876", json.dumps(out))


class Modules(unittest.TestCase):
    def listing(self, stdout="", code=0, error=None):
        done = subprocess.CompletedProcess([], code, stdout)
        with mock.patch("subprocess.run", side_effect=error, return_value=done):
            return run.modules()

    def test_keeps_only_graphics_module_names(self):
        got = self.listing("/apps/modulefiles:\ngcc/12.3.0\nmesa/\nmesa/22.1(default)\n"
                           "virtualgl/3.1\n")
        self.assertEqual(got, {"status": "listed", "mesa_or_zink": ["mesa/", "mesa/22.1"],
                               "related": ["virtualgl/3.1"]})

    def test_failure_or_empty_listing_is_unavailable_not_absent(self):
        for kwargs in ({"code": 127, "stdout": "bash: module: command not found"}, {},
                       {"error": subprocess.TimeoutExpired("module", 1)}):
            self.assertEqual(self.listing(**kwargs)["status"], "unavailable")


class Submit(unittest.TestCase):
    """job.sh submit, with a stand-in for sbatch on PATH."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "job.sh"), self.dir)
        self.tool("sbatch", 'echo x >>"$0.calls"; exit "${SBATCH_EXIT:-0}"')

    def tool(self, name, body):
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write("#!/bin/sh\n%s\n" % body)
        os.chmod(path, 0o755)

    def submit(self, **env):
        base = {"PATH": self.dir + os.pathsep + os.environ["PATH"], "ACCOUNT": "a"}
        return subprocess.run(["bash", "job.sh", "submit"], cwd=self.dir,
                              env=dict(base, **env), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE).returncode

    def calls(self):
        try:
            with open(os.path.join(self.dir, "sbatch.calls")) as f:
                return len(f.readlines())
        except FileNotFoundError:
            return 0

    def test_a_queued_or_failed_submission_cannot_be_repeated(self):
        for code in ("0", "1"):
            self.setUp()
            self.submit(SBATCH_EXIT=code)
            self.assertNotEqual(self.submit(), 0)
            self.assertEqual(self.calls(), 1)

    def test_refused_environments_never_reach_sbatch_or_spend_the_attempt(self):
        custom = os.path.join(self.dir, "env.sh")
        open(custom, "w").close()
        for env in ({"LD_PRELOAD": "x.so"}, {"LD_AUDIT": "x.so"}, {"BASH_ENV": custom},
                    {"CUDA_VISIBLE_DEVICES": "0"}, {"SLURM_JOB_ID": "1"}):
            self.assertNotEqual(self.submit(**env), 0, env)
        self.assertEqual(self.calls(), 0)
        self.assertEqual(self.submit(), 0)

    @unittest.skipIf(os.geteuid() == 0, "root can write any file")
    def test_the_site_bash_env_is_accepted_only_if_the_user_cannot_write_it(self):
        site = os.path.join(self.dir, "site-init")
        open(site, "w").close()
        script = os.path.join(self.dir, "job.sh")
        with open(script) as f:
            text = f.read()
        self.assertIn("/apps/lmod/lmod/init/bash", text)
        with open(script, "w") as f:
            f.write(text.replace("/apps/lmod/lmod/init/bash", site))
        self.assertNotEqual(self.submit(BASH_ENV=site), 0)
        os.chmod(site, 0o444)
        self.assertEqual(self.submit(BASH_ENV=site), 0)


class Output(unittest.TestCase):
    def test_result_is_written_once_into_a_fresh_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            run.write(out, {"decision": "pass"})
            with self.assertRaises(FileExistsError):
                run.write(out, {"decision": "missing"})
            with open(os.path.join(out, "result.json")) as f:
                self.assertEqual(json.load(f), {"decision": "pass"})


if __name__ == "__main__":
    unittest.main()
