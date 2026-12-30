#!/usr/bin/env python3
"""E13r harness tests. No GPU, no allocation: discovery and probe are stand-in programs."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import run

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE_DISCOVERY = """import json, os, sys
os.mkdir(sys.argv[1])
with open(os.path.join(sys.argv[1], "..", "..", "seen-env.json"), "w") as f:
    json.dump(dict(os.environ), f)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.json")) as src:
    text = src.read()
if text:
    with open(os.path.join(sys.argv[1], "result.json"), "w") as f:
        f.write(text)
"""
FAKE_PROBE = """#!/bin/sh
d=$(dirname "$0")
echo "$@" >"$d/probe.argv"
env >"$d/probe.env"
echo private-diagnostic >&2
printf '%s\\n' "${FAKE_LINE:-stage=done}"
exit "${FAKE_EXIT:-0}"
"""
ENV = {"PATH": os.environ["PATH"], "CUDA_VISIBLE_DEVICES": "0", "SLURM_JOB_GPUS": "3"}
TRUSTED = {"status": "pass", "reason": "trusted", "realpath": None, "package": None}


def good():
    return {"decision": "pass",
            "device": {"status": "pass", "identity_verified": True},
            "libraries": {"status": "pass", "evidence": {
                "egl_manifests": [{"path": run.EGL_MANIFEST, "status": "pass",
                                   "library_path": "libEGL_mesa.so.0"}],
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


def tree(root):
    """A staged research/ layout with stand-ins for every program."""
    for name in run.E13A_FILES:
        write(os.path.join(root, name), "frozen " + name)
    write(os.path.join(root, "zink/run.py"), FAKE_DISCOVERY)
    write(os.path.join(root, "zink/data/e13a-attempt1/manifest.sha256"),
          "".join("%s  %s\n" % (digest(os.path.join(root, n)), n) for n in run.E13A_FILES))
    write(os.path.join(root, "translated/probe"), FAKE_PROBE, 0o755)
    write(os.path.join(root, "translated/probe.sha256"),
          "%s  probe\n" % digest(os.path.join(root, "translated/probe")))
    write(os.path.join(root, "manifest.sha256"), "staged\n")


class Collect(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        tree(self.root)
        self.out = os.path.join(self.root, "translated", "out")

    def collect(self, result=None, env=None, node=lambda: (226, 128), icd=lambda path: TRUSTED):
        write(os.path.join(self.root, "zink/result.json"),
              result if isinstance(result, str) else json.dumps(good() if result is None else result))
        shutil.rmtree(self.out, ignore_errors=True)
        returned = run.collect(self.root, self.out, dict(ENV, **(env or {})), True, node, icd)
        with open(os.path.join(self.out, "run.json")) as f:
            saved = json.load(f)
        self.assertEqual(saved, returned)
        return saved

    def launched(self):
        return os.path.exists(os.path.join(self.root, "translated/probe.argv"))

    def test_pass_launches_probe_with_exactly_the_planned_environment(self):
        got = self.collect(env={"SLURM_STEP_ID": "0"})
        self.assertEqual((got["outcome"], got["reason"]), ("probe-exit-zero",) * 2)
        with open(os.path.join(self.root, "translated/seen-env.json")) as f:
            discovery = json.load(f)
        self.assertNotIn("LD_LIBRARY_PATH", discovery)
        for name in run.PROBE_ENV:
            self.assertNotIn(name, discovery)
        with open(os.path.join(self.root, "translated/probe.env")) as f:
            probe = dict(line.rstrip("\n").split("=", 1) for line in f if "=" in line)
        self.assertNotIn("LD_LIBRARY_PATH", probe)
        for name, value in dict(run.PROBE_ENV, CUDA_VISIBLE_DEVICES="0", SLURM_JOB_GPUS="3",
                                SLURM_STEP_ID="0").items():
            self.assertEqual(probe[name], value)
        with open(os.path.join(self.root, "translated/probe.argv")) as f:
            self.assertEqual(f.read(), "226 128\n")
        with open(os.path.join(self.out, "probe.stdout"), "rb") as f:
            self.assertEqual(f.read(), b"stage=done\n")
        self.assertTrue(got["environment"]["ld_library_path_was_set"])
        self.assertGreater(got["probe"]["stderr_bytes"], 0)
        self.assertNotIn("private-diagnostic", json.dumps(got))
        self.assertNotIn("probe.stderr", os.listdir(self.out))

    def test_a_failing_probe_keeps_its_status_and_output(self):
        got = self.collect(env={"FAKE_EXIT": "7", "FAKE_LINE": "gate=fail"})
        self.assertEqual((got["outcome"], got["reason"]), ("probe-failed", "probe-exit-nonzero"))
        self.assertEqual(got["probe"]["exit_status"], 7)
        with open(os.path.join(self.out, "probe.stdout")) as f:
            self.assertEqual(f.read(), "gate=fail\n")

    def test_identifiers_in_probe_output_are_withheld(self):
        got = self.collect(env={"FAKE_LINE": "bus=0000:ca:00.0"})
        self.assertEqual(got["reason"], "probe-stdout-withheld")
        self.assertTrue(got["probe"]["stdout_withheld"])
        self.assertNotIn("probe.stdout", os.listdir(self.out))

    def test_every_failed_gate_prevents_the_probe(self):
        def with_(path, value):
            result = good()
            target = result
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return result

        libs = ("libraries", "evidence")
        cases = [
            (with_(("decision",), "inconclusive"), {}, "decision-not-pass"),
            (with_(("device", "identity_verified"), False), {}, "identity-unverified"),
            (with_(("device", "status"), "denied"), {}, "device-not-pass"),
            (with_(("libraries", "status"), "inconclusive"), {}, "libraries-not-pass"),
            (with_(libs + ("egl_manifests",), []), {}, "mesa-egl-manifest-missing"),
            (with_(libs + ("vulkan_icds", 0, "status"), "inconclusive"), {},
             "nvidia-vulkan-icd-missing"),
            (with_(libs + ("vulkan_icds", 0, "library_path"), "/usr/lib64/libvulkan_lvp.so"), {},
             "nvidia-vulkan-icd-missing"),
        ]
        cases += [(good(), {name: ""}, "loader-variable-set") for name in (
            "LD_PRELOAD", "LD_AUDIT", "VK_INSTANCE_LAYERS", "VK_LAYER_PATH", "VK_DRIVER_FILES",
            "__EGL_VENDOR_LIBRARY_DIRS", "MESA_LOADER_DRIVER_OVERRIDE", "LIBGL_ALWAYS_SOFTWARE",
            "GALLIUM_DRIVER", "DRI_PRIME", "__NV_PRIME_RENDER_OFFLOAD",
            "__VK_LAYER_NV_optimus", "MESA_VK_DEVICE_SELECT", "VK_LOADER_DEVICE_SELECT",
            "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "__NV_PRIME_RENDER_OFFLOAD_PROVIDER")]
        for result, env, reason in cases:
            got = self.collect(result, env)
            self.assertEqual((got["outcome"], got["reason"]), ("stopped", reason), env)
            self.assertFalse(self.launched(), reason)

    def test_a_parent_still_holding_the_library_path_runs_nothing(self):
        got = self.collect(env={"LD_LIBRARY_PATH": "/site/lib"})
        self.assertEqual(got["reason"], "parent-library-path-set")
        self.assertIsNone(got["discovery"])
        self.assertFalse(self.launched())

    def test_an_untrusted_icd_library_prevents_the_probe(self):
        seen = []
        def icd(path):
            seen.append(path)
            return dict(TRUSTED, status="stop")
        got = self.collect(icd=icd)
        self.assertEqual(got["reason"], "nvidia-icd-library-untrusted")
        self.assertEqual(seen, ["/usr/lib64/libGLX_nvidia.so.1"])
        self.assertFalse(self.launched())

    def test_unverifiable_render_node_prevents_the_probe(self):
        def boom():
            raise RuntimeError("0000:ca:00.0")
        got = self.collect(node=boom)
        self.assertEqual(got["reason"], "render-node-rederivation-failed")
        self.assertNotIn("ca:00", json.dumps(got))
        self.assertFalse(self.launched())

    def test_no_result_or_changed_inputs_stop_before_the_probe(self):
        self.assertEqual(self.collect("")["reason"], "discovery-no-result")
        write(os.path.join(self.root, "zink/device.py"), "edited")
        self.assertEqual(self.collect()["reason"], "e13a-files-changed")
        tree(self.root)
        with open(os.path.join(self.root, "translated/probe"), "a") as f:
            f.write("# edited\n")
        self.assertEqual(self.collect()["reason"], "probe-missing-or-changed")
        self.assertFalse(self.launched())

    def test_timeouts_are_recorded(self):
        write(os.path.join(self.root, "translated/probe"), "#!/bin/sh\nexec sleep 5\n", 0o755)
        write(os.path.join(self.root, "translated/probe.sha256"),
              "%s  probe\n" % digest(os.path.join(self.root, "translated/probe")))
        with mock.patch.object(run, "PROBE_TIMEOUT_S", 0.2):
            got = self.collect()
        self.assertEqual((got["outcome"], got["reason"]), ("probe-failed", "probe-timeout"))
        slow = os.path.join(self.root, "zink/run.py")
        write(slow, "import time\ntime.sleep(5)\n")
        write(os.path.join(self.root, "zink/data/e13a-attempt1/manifest.sha256"),
              "".join("%s  %s\n" % (digest(os.path.join(self.root, n)), n) for n in run.E13A_FILES))
        with mock.patch.object(run, "DISCOVERY_TIMEOUT_S", 0.2):
            self.assertEqual(self.collect()["reason"], "discovery-timeout")


class IcdLibrary(unittest.TestCase):
    PATH = "/usr/lib64/libGLX_nvidia.so.1"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.library = self.root + self.PATH
        write(self.library, "elf")

    def check(self, path=PATH, owned=True):
        def rpm(argv):
            return subprocess.CompletedProcess(argv, 0 if owned else 1,
                                               "nvidia 1-1 x86_64\n" if owned else "not owned\n")
        return run.icd_library(path, self.root, rpm)

    def test_a_trusted_library_passes_with_or_without_a_package(self):
        self.assertEqual(self.check(), {"status": "pass", "reason": "trusted",
                                        "realpath": self.PATH, "package": "nvidia 1-1 x86_64"})
        got = self.check(owned=False)
        self.assertEqual((got["status"], got["package"]), ("pass", None))

    def test_writable_relocated_missing_or_relative_libraries_stop(self):
        for path in ("libGLX_nvidia.so.0", None, "/usr/lib64/libGLX_nvidia.so.9"):
            self.assertEqual(self.check(path)["status"], "stop", path)
        for target, mode in ((self.library, 0o666), (os.path.dirname(self.library), 0o775)):
            before = os.stat(target).st_mode
            os.chmod(target, mode)
            self.assertEqual(self.check()["status"], "stop", target)
            os.chmod(target, before)
        os.remove(self.library)
        write(self.root + "/home/x/libGLX_nvidia.so.1", "elf")
        os.symlink(self.root + "/home/x/libGLX_nvidia.so.1", self.library)
        self.assertEqual(self.check()["status"], "stop")


class Submit(unittest.TestCase):
    """job.sh submit on a staged tree, with stand-ins for sbatch and build.sh."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        tree(self.root)
        self.dir = os.path.join(self.root, "translated")
        for name in ("probe", "probe.sha256"):
            os.remove(os.path.join(self.dir, name))
        shutil.copy(os.path.join(HERE, "job.sh"), self.dir)
        write(os.path.join(self.dir, "build.sh"), "printf '#!/bin/sh\\n' >probe; chmod 700 probe\n")
        write(os.path.join(self.dir, "sbatch"), '#!/bin/sh\necho x >>"$0.calls"\n', 0o755)
        write(os.path.join(self.root, "manifest.sha256"),
              "%s  translated/build.sh\n" % digest(os.path.join(self.dir, "build.sh")))

    def submit(self, **env):
        base = {"PATH": self.dir + os.pathsep + os.environ["PATH"], "ACCOUNT": "a"}
        done = subprocess.run(["bash", "job.sh", "submit"], cwd=self.dir, env=dict(base, **env),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.stderr = done.stderr
        return done.returncode

    def calls(self):
        try:
            with open(os.path.join(self.dir, "sbatch.calls")) as f:
                return len(f.readlines())
        except FileNotFoundError:
            return 0

    def test_refusals_and_build_failure_do_not_spend_the_attempt(self):
        for env in ({"LD_PRELOAD": "x.so"}, {"VK_LAYER_PATH": "x"}, {"CUDA_VISIBLE_DEVICES": "0"},
                    {"SLURM_JOB_ID": "1"}, {"MESA_LOADER_DRIVER_OVERRIDE": "zink"},
                    {"DRI_PRIME": "1"}, {"__NV_PRIME_RENDER_OFFLOAD": "1"}):
            self.assertNotEqual(self.submit(**env), 0, env)
        build = os.path.join(self.dir, "build.sh")
        with open(build) as f:
            working = f.read()
        write(build, "exit 1\n")
        write(os.path.join(self.root, "manifest.sha256"),
              "%s  translated/build.sh\n" % digest(build))
        self.assertNotEqual(self.submit(), 0)
        write(build, working)
        self.assertNotEqual(self.submit(), 0)  # differs from the staged manifest
        write(os.path.join(self.root, "manifest.sha256"),
              "%s  translated/build.sh\n" % digest(build))
        self.assertEqual(self.calls(), 0)
        self.assertEqual(self.submit(), 0, self.stderr)
        self.assertNotEqual(self.submit(), 0)
        self.assertEqual(self.calls(), 1)


if __name__ == "__main__":
    unittest.main()
