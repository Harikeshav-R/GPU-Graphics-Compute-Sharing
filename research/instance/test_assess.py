"""Offline verdict tests for E14 (assess.py); every evidence directory is synthetic."""
import hashlib
import itertools
import json
import os
import random
import tempfile
import unittest

import assess

ARMS = list(itertools.product((0, 1), (0, 1), (0, 1), (0, 1, 2)))
random.Random(1401).shuffle(ARMS)
PRIMARY = {e: (0, 1, 1, e) for e in (0, 1, 2)}


def probe(arm, **changes):
    l, v, z, e = arm
    value = {"schema": "e14.probe.v1", "L": l, "V": v, "Z": z, "E": e, "status": "ok",
             "reason": None, "identity_match": True, "instance_result": 0,
             "enumerate_result": 0, "device_count": 1, "matched_count": 1, "nvidia_count": 1,
             "matched": {"driver_name": "NVIDIA", "driver_info": "580.95.05",
                         "physical_device_drm": True, "render_advertised": True,
                         "render_matches": True}}
    value.update(changes)
    return value


FAILED = dict(instance_result=-9, enumerate_result=None, device_count=None, matched_count=None,
              nvidia_count=None, matched=None)
INCOMPLETE = dict(enumerate_result=5, device_count=None, matched_count=None, nvidia_count=None,
                  matched=None)
MISSING = dict(matched_count=0, nvidia_count=0, matched=None)


def row(index, arm):
    l, v, z, e = arm
    return {"index": index, "L": l, "V": v, "Z": z, "E": e,
            "env": {"LD_LIBRARY_PATH": ("unset", "inherited")[l],
                    "VK_DRIVER_FILES": ("unset", "nvidia")[v],
                    "MESA_LOADER_DRIVER_OVERRIDE": ("unset", "zink")[z],
                    "__EGL_VENDOR_LIBRARY_FILENAMES": ("unset", "mesa", "mesa+nvidia")[e],
                    "DISPLAY": "unset", "WAYLAND_DISPLAY": "unset"},
            "exit_status": 0, "timed_out": False, "stderr_bytes": 0,
            "loader_log": {"errors": 0, "warnings": 0}, "stdout_sha256": "0" * 64,
            "probe": probe(arm)}


def evidence():
    return {"study": "e14", "schema": 1, "stage": "complete", "outcome": "complete",
            "reason": "all-rows-run", "seed": 1401,
            "base_revision": "f494aabf83746576481a5ac05215fd29b9edb5e3",
            "environment": {"ld_library_path_was_set": True, "loader_variables_set": [],
                            "cuda_visible_devices_set": True},
            "discovery": {"exit_status": 0, "timed_out": False, "decision": "pass"},
            "libraries_trust": {"vulkan_nvidia": {"status": "pass"},
                                "egl_nvidia": {"status": "pass"}},
            "preflight": {"status": "pass", "failed": []},
            "order": [list(arm) for arm in ARMS],
            "rows": [row(i, arm) for i, arm in enumerate(ARMS)]}


def find(run, arm):
    return run["rows"][ARMS.index(arm)]


def set_probe(run, arm, **changes):
    find(run, arm)["probe"] = probe(arm, **changes)


class Case(unittest.TestCase):
    def judge(self, run, tamper=False):
        with tempfile.TemporaryDirectory() as directory:
            os.mkdir(os.path.join(directory, "e13a"))
            data = json.dumps({"study": "e13a", "decision": "pass"}).encode()
            with open(os.path.join(directory, "e13a", "result.json"), "wb") as f:
                f.write(data + (b" " if tamper else b""))
            run["discovery"]["result_sha256"] = hashlib.sha256(data).hexdigest()
            with open(os.path.join(directory, "run.json"), "w") as f:
                json.dump(run, f)
            return assess.assess(directory)

    def assertInconclusive(self, run, reason, **kwargs):
        out = self.judge(run, **kwargs)
        self.assertEqual(("inconclusive", reason), (out["verdict"], out["reason"]))
        self.assertIsNone(out["primary"])

    def test_all_arms_available_means_e13r_not_reproduced(self):
        out = self.judge(evidence())
        self.assertEqual("e13r-failure-not-reproduced", out["verdict"])
        self.assertEqual({"E0": True, "E1": True, "E2": True},
                         out["primary"]["strict_single_device"])
        self.assertEqual(24, len(out["table"]))

    def test_mesa_only_instance_failure_is_selector_associated_loss(self):
        run = evidence()
        set_probe(run, PRIMARY[1], **FAILED)
        out = self.judge(run)
        self.assertEqual("selector-associated-loss", out["verdict"])
        self.assertEqual({"E0": "available", "E1": "instance-failed", "E2": "available"},
                         out["primary"]["endpoints"])
        numeric = [r for r in out["table"] if (r["L"], r["V"], r["Z"], r["E"]) == PRIMARY[1]]
        self.assertEqual(-9, numeric[0]["instance_result"])

    def test_missing_gpu_is_loss_but_reported_apart_from_instance_failure(self):
        run = evidence()
        set_probe(run, PRIMARY[1], **MISSING)
        out = self.judge(run)
        self.assertEqual("selector-associated-loss", out["verdict"])
        self.assertEqual("gpu-missing", out["primary"]["endpoints"]["E1"])

    def test_extra_device_keeps_availability_but_fails_strict_gate(self):
        run = evidence()
        set_probe(run, PRIMARY[0], device_count=2)
        out = self.judge(run)
        self.assertEqual("e13r-failure-not-reproduced", out["verdict"])
        self.assertFalse(out["primary"]["strict_single_device"]["E0"])

    def test_duplicated_gpu_and_incomplete_enumeration_are_not_available(self):
        run = evidence()
        set_probe(run, PRIMARY[0], device_count=2, matched_count=2, nvidia_count=2, matched=None)
        set_probe(run, PRIMARY[2], **INCOMPLETE)
        out = self.judge(run)
        self.assertEqual({"E0": "gpu-duplicated", "E1": "available", "E2": "enumeration-failed"},
                         out["primary"]["endpoints"])
        self.assertEqual("mixed", out["verdict"])

    def test_all_primary_failures_are_unresolved(self):
        run = evidence()
        for arm in PRIMARY.values():
            set_probe(run, arm, **FAILED)
        self.assertEqual("common-failure-unresolved", self.judge(run)["verdict"])

    def test_primary_ignores_other_arms_which_show_as_diagnostic_differences(self):
        run = evidence()
        set_probe(run, (1, 1, 1, 1), **FAILED)
        out = self.judge(run)
        self.assertEqual("e13r-failure-not-reproduced", out["verdict"])
        self.assertEqual(1, len(out["diagnostics"]["L"]["differ"]))
        self.assertEqual(12, out["diagnostics"]["L"]["pairs"])
        self.assertEqual(1, len(out["diagnostics"]["E0-E1"]["differ"]))
        self.assertEqual([], out["diagnostics"]["E0-E2"]["differ"])
        self.assertEqual("available/instance-failed/available",
                         out["e_patterns"]["L1V1Z1"])
        self.assertEqual("available/available/available", out["e_patterns"]["L0V1Z1"])

    def test_missing_row(self):
        run = evidence()
        del run["rows"][5]
        self.assertInconclusive(run, "row-count")

    def test_duplicated_row(self):
        run = evidence()
        run["rows"][5] = run["rows"][4]
        self.assertInconclusive(run, "row-order")

    def test_wrong_order_even_when_rows_and_order_agree(self):
        run = evidence()
        run["order"][0], run["order"][1] = run["order"][1], run["order"][0]
        arms = [tuple(a) for a in run["order"]]
        run["rows"] = [row(i, arm) for i, arm in enumerate(arms)]
        self.assertInconclusive(run, "order")

    def test_wrong_environment_controls(self):
        for name, value in (("__EGL_VENDOR_LIBRARY_FILENAMES", "other"),
                            ("LD_LIBRARY_PATH", "other"), ("DISPLAY", "set")):
            run = evidence()
            run["rows"][3]["env"][name] = value
            self.assertInconclusive(run, "row-env:3")

    def test_inherited_library_path_absent_voids_the_factor(self):
        run = evidence()
        run["environment"]["ld_library_path_was_set"] = False
        self.assertInconclusive(run, "no-inherited-library-path")

    def test_prechecks(self):
        for path, value, reason in (
                (("preflight", "status"), "stop", "preflight"),
                (("discovery", "decision"), "missing", "discovery"),
                (("libraries_trust", "egl_nvidia"), {"status": "stop"}, "library-trust"),
                (("environment", "loader_variables_set"), ["VK_ICD_FILENAMES"],
                 "inherited-selection"),
                (("outcome",), "stopped", "outcome"),
                (("seed",), 1400, "seed")):
            run = evidence()
            target = run
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            self.assertInconclusive(run, reason)

    def test_changed_discovery_result(self):
        self.assertInconclusive(evidence(), "hash-mismatch:e13a/result.json", tamper=True)

    def test_child_failures_and_identity(self):
        for changes, reason in (
                (dict(exit_status=-11, probe=None), "row-probe:0"),
                (dict(exit_status=None, timed_out=True, probe=None), "row-probe:0"),
                (dict(exit_status=1), "row-process:0"),
                (dict(exit_status=-11), "row-process:0"),
                (dict(exit_status=None, timed_out=True), "row-process:0"),
                (dict(timed_out=True), "row-process:0"),
                (dict(probe=None), "row-probe:0"),
                (dict(probe=probe(ARMS[0], identity_match=False)), "row-identity:0"),
                (dict(probe=probe(ARMS[0], status="guard_fail", reason="render-node")),
                 "row-probe:0"),
                (dict(probe=probe(ARMS[0], E=(ARMS[0][3] + 1) % 3)), "row-probe:0"),
                (dict(probe=probe(ARMS[0], instance_result=-3)), "row-contradiction:0"),
                (dict(probe=probe(ARMS[0], device_count=None)), "row-contradiction:0"),
                (dict(probe=probe(ARMS[0], matched_count=2)), "row-contradiction:0")):
            run = evidence()
            run["rows"][0].update(changes)
            self.assertInconclusive(run, reason)

    def test_unjudged_study_still_tabulates_the_rows_it_has(self):
        run = evidence()
        del run["rows"][5]
        self.assertEqual(23, len(self.judge(run)["table"]))

    def test_missing_record(self):
        with tempfile.TemporaryDirectory() as directory:
            out = assess.assess(directory)
        self.assertEqual("inconclusive", out["verdict"])


if __name__ == "__main__":
    unittest.main()
