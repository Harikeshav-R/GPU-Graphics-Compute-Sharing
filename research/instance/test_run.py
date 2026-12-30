#!/usr/bin/env python3
"""E14 harness tests. No GPU, no allocation: discovery and probe are stand-in programs."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from unittest import mock

import run

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
EGL_NVIDIA = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
UUID = bytes(range(1, 17))
FAKE_DISCOVERY = """import json, os, sys
os.mkdir(sys.argv[1])
with open(os.path.join(sys.argv[1], "..", "..", "seen-env.json"), "w") as f:
    json.dump(dict(os.environ), f)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.json")) as src:
    with open(os.path.join(sys.argv[1], "result.json"), "w") as f:
        f.write(src.read())
"""
# FAKE_AT names the call (0-based) on which the Python in FAKE_DO runs before the row is
# printed.
FAKE_PROBE = """#!%s -S
import json, os, signal, sys, time
d = os.path.dirname(os.path.abspath(__file__))
calls = os.path.join(d, "calls")
n = len(open(calls).readlines()) if os.path.exists(calls) else 0
with open(calls, "a") as f:
    print(*sys.argv[1:], file=f)
with open(os.path.join(d, "stdin.%%d" %% n), "wb") as f:
    f.write(sys.stdin.buffer.read())
with open(os.path.join(d, "env.%%d" %% n), "w") as f:
    json.dump(dict(os.environ), f)
print("ERROR: private-diagnostic", file=sys.stderr)
row = dict(zip("LVZE", map(int, sys.argv[1:5])), schema="e14.probe.v1", status="ok",
           reason=None, identity_match=True, instance_result=0, enumerate_result=0,
           device_count=1, matched_count=1, nvidia_count=1, matched={"driver_name": "x"})
if os.environ.get("FAKE_AT") == str(n):
    exec(os.environ["FAKE_DO"])
print(json.dumps(row))
""" % sys.executable
ENV = {"PATH": os.environ["PATH"], "CUDA_VISIBLE_DEVICES": "0", "SLURM_JOB_GPUS": "3"}
TRUSTED = {"status": "pass", "reason": "trusted", "realpath": None, "package": None}


def good():
    return {"decision": "pass",
            "device": {"status": "pass", "identity_verified": True},
            "libraries": {"status": "pass", "evidence": {
                "egl_manifests": [
                    {"path": run.EGL_MESA, "status": "pass", "library_path": "libEGL_mesa.so.0"},
                    {"path": EGL_NVIDIA, "status": "pass", "library_path": "libEGL_nvidia.so.0"}],
                "vulkan_icds": [{"path": run.VK_ICD, "status": "pass",
                                 "library_path": "/usr/lib64/libGLX_nvidia.so.1"}]}}}


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def listing(root, names):
    return "".join("%s  %s\n" % (digest(os.path.join(root, n)), n) for n in names)


def tree(root):
    """A staged research/ layout with stand-ins for every program."""
    for name in run.translated.E13A_FILES:
        write(os.path.join(root, name), "frozen " + name)
    write(os.path.join(root, "zink/run.py"), FAKE_DISCOVERY)
    write(os.path.join(root, "zink/data/e13a-attempt1/manifest.sha256"),
          listing(root, run.translated.E13A_FILES))
    write(os.path.join(root, "translated/run.py"), "frozen translated")
    write(os.path.join(root, "translated/data/e13r-attempt1/manifest.sha256"),
          listing(root, ["translated/run.py"]))
    write(os.path.join(root, "instance/probe"), FAKE_PROBE, 0o755)
    write(os.path.join(root, "instance/probe.sha256"),
          "%s  probe\n" % digest(os.path.join(root, "instance/probe")))
    write(os.path.join(root, "manifest.sha256"), "staged\n")
    write(os.path.join(root, "base-revision"), "f494aab\n")


class Order(unittest.TestCase):
    def test_every_combination_once_in_the_registered_shuffle(self):
        cells = run.order()
        self.assertEqual(len(set(cells)), 24)
        self.assertEqual(len(cells), 24)
        self.assertNotEqual(cells, sorted(cells))
        self.assertEqual(cells, run.assess.ORDER)


class Mapping(unittest.TestCase):
    def test_node_and_uuid_come_from_the_same_single_cuda_query(self):
        text = "GPU-%s" % uuid.UUID(bytes=UUID)
        queries = []

        class Host:
            environ = {}

            def cuda_identity(self):
                queries.append(1)
                return 1, text, "0000:01:00.0"

        class Device:
            PCI_ROOT = "/pci"

            def allocation(self, environ, evidence):
                return "0"

            def identity(self, host, token, evidence):
                host.cuda_identity()
                return "0000:01:00.0"

            def verify_pci(self, host, directory, evidence):
                pass

            def render_node(self, host, bdf, directory, found):
                return "renderD128", os.makedev(226, 128)

        device = Device()
        device.Host = Host
        with mock.patch.object(run.translated, "frozen", lambda name: device):
            self.assertEqual(run.assigned_gpu(), (226, 128, UUID))
        self.assertEqual(len(queries), 1)


class Collect(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        tree(self.root)
        self.work = os.path.join(self.root, "instance")
        self.out = os.path.join(self.work, "out")

    def collect(self, result=None, env=None, library_path="/site/lib", **inject):
        write(os.path.join(self.root, "zink/result.json"),
              json.dumps(good() if result is None else result))
        shutil.rmtree(self.out, ignore_errors=True)
        if os.path.exists(os.path.join(self.work, "calls")):
            os.remove(os.path.join(self.work, "calls"))
        inject.setdefault("gpu", lambda: (226, 128, UUID))
        inject.setdefault("icd", lambda path: TRUSTED)
        inject.setdefault("egl", lambda name: TRUSTED)
        returned = run.collect(self.root, self.out, dict(ENV, **(env or {})), library_path,
                               **inject)
        with open(os.path.join(self.out, "run.json")) as f:
            saved = json.load(f)
        self.assertEqual(saved, returned)
        return saved

    def calls(self):
        try:
            with open(os.path.join(self.work, "calls")) as f:
                return f.read().splitlines()
        except FileNotFoundError:
            return []

    def test_every_child_gets_exactly_its_arm_environment_and_the_uuid_on_stdin(self):
        got = self.collect(env={"DISPLAY": ":0", "WAYLAND_DISPLAY": "w", "SLURM_STEP_ID": "0"})
        self.assertEqual((got["outcome"], got["reason"]), ("complete", "all-rows-run"))
        self.assertEqual(self.calls(),
                         ["%d %d %d %d 226 128" % cell for cell in run.order()])
        egl = {0: None, 1: run.EGL_MESA, 2: run.EGL_MESA + ":" + EGL_NVIDIA}
        for index, (L, V, Z, E) in enumerate(run.order()):
            with open(os.path.join(self.work, "env.%d" % index)) as f:
                env = json.load(f)
            with open(os.path.join(self.work, "stdin.%d" % index), "rb") as f:
                self.assertEqual(f.read(), UUID)
            want = {"LD_LIBRARY_PATH": "/site/lib" if L else None,
                    "VK_DRIVER_FILES": run.VK_ICD if V else None,
                    "MESA_LOADER_DRIVER_OVERRIDE": "zink" if Z else None,
                    "__EGL_VENDOR_LIBRARY_FILENAMES": egl[E],
                    "DISPLAY": None, "WAYLAND_DISPLAY": None,
                    "VK_LOADER_DEBUG": "error,warn",
                    "CUDA_VISIBLE_DEVICES": "0", "SLURM_JOB_GPUS": "3", "SLURM_STEP_ID": "0"}
            self.assertEqual({name: env.get(name) for name in want}, want, index)
            # The analysis accepts the row the runner records.
            run.assess.check_row(index, got["rows"][index])
            self.assertEqual(got["rows"][index]["loader_log"], {"errors": 1, "warnings": 0})
        with open(os.path.join(self.work, "seen-env.json")) as f:
            discovery = json.load(f)
        for name in ("LD_LIBRARY_PATH", "DISPLAY", "WAYLAND_DISPLAY", "VK_LOADER_DEBUG"):
            self.assertNotIn(name, discovery)
        self.assertEqual(got["environment"]["display_was_set"], True)
        self.assertEqual(got["environment"]["ld_library_path_was_set"], True)
        text = json.dumps(got)
        for private in ("/site/lib", "private-diagnostic", UUID.hex(),
                        str(uuid.UUID(bytes=UUID))):
            self.assertNotIn(private, text)
        self.assertEqual(sorted(os.listdir(self.out)), ["e13a", "run.json"])

    def test_numeric_vulkan_failures_are_data_and_the_matrix_continues(self):
        for action in (
                "row.update(instance_result=-9, enumerate_result=None, device_count=None, "
                "matched_count=None, nvidia_count=None, matched=None)",
                "row.update(enumerate_result=-3, device_count=None, matched_count=None, "
                "nvidia_count=None, matched=None)"):
            got = self.collect(env={"FAKE_AT": "1", "FAKE_DO": action})
            self.assertEqual((got["outcome"], len(got["rows"])), ("complete", 24), action)

    def test_any_other_child_outcome_stops_the_matrix(self):
        cases = [
            ("sys.exit(2)", "probe-guard-failed"),
            ("sys.exit(1)", "probe-exit-nonzero"),
            ("os.kill(os.getpid(), signal.SIGSEGV)", "probe-crashed"),
            ("print(json.dumps(row), flush=True); os.kill(os.getpid(), signal.SIGSEGV)",
             "probe-crashed"),
            ("time.sleep(5)", "probe-timeout"),
            ("sys.exit(0)", "probe-invalid-row"),
            ("print('{'); sys.exit(0)", "probe-invalid-row"),
            ("print(json.dumps(row))", "probe-invalid-row"),
            ("row.pop('instance_result')", "probe-invalid-row"),
            ("row['instance_result'] = '0'", "probe-invalid-row"),
            ("row['identity_match'] = False", "probe-invalid-row"),
            ("row['E'] = (row['E'] + 1) % 3", "probe-invalid-row"),
            ("row['matched_count'] = 2", "probe-invalid-row"),
            ("row['status'] = 'guard_fail'", "probe-invalid-row"),
            ("print('0000:ca:00.0'); sys.exit(0)", "probe-stdout-withheld"),
        ]
        for action, reason in cases:
            got = self.collect(env={"FAKE_AT": "2", "FAKE_DO": action}, probe_timeout=1)
            self.assertEqual((got["outcome"], got["reason"]), ("stopped", reason), action)
            self.assertEqual((len(self.calls()), len(got["rows"])), (3, 3), action)
            self.assertNotIn("ca:00", json.dumps(got))

    def test_no_child_starts_that_could_outlive_the_budget(self):
        times = iter([0.0, 1.0, 2.0, 1000.0])
        got = self.collect(clock=lambda: next(times))
        self.assertEqual((got["outcome"], got["reason"]), ("stopped", "budget-exhausted"))
        self.assertEqual(len(self.calls()), 2)

    def test_every_failed_gate_prevents_all_children(self):
        def without_egl_nvidia():
            result = good()
            del result["libraries"]["evidence"]["egl_manifests"][1]
            return result

        def boom():
            raise RuntimeError("0000:ca:00.0")

        stop = dict(TRUSTED, status="inconclusive")
        cases = [
            (dict(result=dict(good(), decision="inconclusive")), "decision-not-pass"),
            (dict(result=without_egl_nvidia()), "nvidia-egl-manifest-missing"),
            (dict(env={"VK_LAYER_PATH": ""}), "loader-variable-set"),
            (dict(env={"__EGL_VENDOR_LIBRARY_FILENAMES": "x"}), "loader-variable-set"),
            (dict(library_path=""), "library-path-not-inherited"),
            (dict(env={"LD_LIBRARY_PATH": "/x"}), "parent-library-path-set"),
            (dict(icd=lambda path: stop), "nvidia-icd-library-untrusted"),
            (dict(egl=lambda name: stop), "nvidia-egl-library-untrusted"),
            (dict(gpu=boom), "assigned-gpu-rederivation-failed"),
            (dict(gpu=lambda: (226, 128, b"short")), "assigned-gpu-rederivation-failed"),
        ]
        for kwargs, reason in cases:
            got = self.collect(**kwargs)
            self.assertEqual((got["outcome"], got["reason"]), ("stopped", reason))
            self.assertNotIn("ca:00", json.dumps(got))
            self.assertEqual(self.calls(), [], reason)

    def test_changed_inputs_stop_before_discovery(self):
        for name, reason in (("zink/device.py", "e13a-files-changed"),
                             ("translated/run.py", "e13r-harness-changed"),
                             ("instance/probe", "probe-missing-or-changed")):
            tree(self.root)
            with open(os.path.join(self.root, name), "a") as f:
                f.write("# edited\n")
            got = self.collect()
            self.assertEqual((got["reason"], got["discovery"]), (reason, None))


class Job(unittest.TestCase):
    """job.sh stage and submit, with stand-ins for sbatch and build.sh."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def test_submit_needs_a_clean_shell_with_a_library_path_and_runs_once(self):
        tree(self.root)
        work = os.path.join(self.root, "instance")
        for name in ("probe", "probe.sha256"):
            os.remove(os.path.join(work, name))
        shutil.copy(os.path.join(HERE, "job.sh"), work)
        write(os.path.join(work, "build.sh"), "printf '#!/bin/sh\\n' >probe; chmod 700 probe\n")
        write(os.path.join(work, "sbatch"), '#!/bin/sh\necho x >>"$0.calls"\n', 0o755)
        write(os.path.join(self.root, "manifest.sha256"),
              listing(self.root, ["instance/build.sh"]))

        def submit(**env):
            base = {"PATH": work + os.pathsep + os.environ["PATH"], "ACCOUNT": "a",
                    "LD_LIBRARY_PATH": "/site/lib"}
            base.update(env)
            return subprocess.run(["bash", "job.sh", "submit"], cwd=work, env=base,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        for env in ({"LD_LIBRARY_PATH": ""}, {"VK_DRIVER_FILES": "x"}, {"LD_PRELOAD": "x.so"},
                    {"CUDA_VISIBLE_DEVICES": "0"}):
            self.assertNotEqual(submit(**env).returncode, 0, env)
        self.assertFalse(os.path.exists(os.path.join(work, "sbatch.calls")))
        done = submit()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotEqual(submit().returncode, 0)
        with open(os.path.join(work, "sbatch.calls")) as f:
            self.assertEqual(f.read(), "x\n")

    @unittest.skipUnless(shutil.which("sha256sum"), "needs sha256sum")
    def test_staging_copies_a_self_verifying_tree(self):
        dest = os.path.join(self.root, "stage")
        done = subprocess.run(["bash", os.path.join(HERE, "job.sh"), "stage", dest, "f494aab"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, 0, done.stderr)
        for name in ("instance/run.py", "instance/assess.py", "instance/probe.cpp",
                     "instance/build.sh", "translated/run.py", "zink/device.py",
                     "INSTANCE.md"):
            self.assertEqual(digest(os.path.join(dest, name)),
                             digest(os.path.join(RESEARCH, name)), name)
        check = subprocess.run(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=dest)
        self.assertEqual(check.returncode, 0)


if __name__ == "__main__":
    unittest.main()
