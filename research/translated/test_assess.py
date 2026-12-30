"""Offline assessment of E13r/E13b evidence. Fixtures follow ../TRANSLATED.md."""
import hashlib
import json
import os
import tempfile
import unittest

import assess

GUARD = """guard.args=ok
guard.env=ok
guard.cuda_device_count=1
guard.cuda_uuid=obtained
guard.pci_vendor=nvidia
guard.render_node=match
guard.vk_device_count=1
guard.vk_vendor_nvidia=1
guard.vk_driver_nvidia_proprietary=1
guard.vk_device_non_cpu=1
guard.vk_model_a100=1
guard.vk_uuid_match=1
guard.vk_drm=match
guard.vk_external_memory_fd=1
guard.vk_compute_only_family=1
guard.vk_nv_cuda_kernel_launch=0
guard.selection=pass
""".splitlines()

RENDER = """render.egl_devices=2
render.egl_device_matches=1
render.egl_vendor=Mesa Project
render.egl_version=1.5
render.gl_vendor=Mesa
render.gl_renderer=zink Vulkan 1.4(NVIDIA A100-PCIE-40GB (NVIDIA_PROPRIETARY))
render.gl_version=4.6 (Core Profile) Mesa 24.2.8
render.gl_ext_memory_object=true
render.gl_ext_memory_object_fd=true
render.uuid_match=true
render.clear_expected=17,34,51,255
render.clear_actual=17,34,51,255
render.inside_xy=32,24
render.inside_expected=204,153,102,255
render.inside_actual=204,153,102,255
render.outside_xy=4,4
render.outside_expected=17,34,51,255
render.outside_actual=17,34,51,255
render.negative_expected=17,34,51,255
render.negative_match=false
render.status=pass
""".splitlines()

SUCCESS = GUARD + RENDER + ["probe.result=pass"]


def render_failure(token, last_key, replace=None):
    """Transcript that stops after render.<last_key> with render.fail=<token>."""
    cut = next(i for i, line in enumerate(RENDER) if line.startswith("render.%s=" % last_key))
    lines = RENDER[:cut + 1]
    if replace is not None:
        lines = lines[:-1] + ["render.%s=%s" % (last_key, replace)]
    return GUARD + lines + ["render.fail=" + token, "render.status=fail",
                            "probe.stop=render", "probe.result=fail"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def discovery(decision="pass", identity=True):
    status = "pass" if decision == "pass" else decision
    return {"study": "e13a", "schema": 1, "decision": decision, "reason": "r",
            "e13b_enabled": decision == "pass",
            "device": {"status": "pass", "identity_verified": identity, "evidence": {"x": 1}},
            "libraries": {"status": status, "reason": "r",
                          "evidence": {"shadowed_by_library_path": []}}}


class Evidence(unittest.TestCase):
    def assess(self, lines=SUCCESS, exit_status=0, timed_out=False, result=None,
               tail="\n", run_edit=None, launched=True):
        result = discovery() if result is None else result
        result_bytes = json.dumps(result).encode()
        stdout = ("\n".join(lines) + tail).encode() if lines else b""
        run = {"study": "e13r", "schema": 1, "stage": "complete",
               "outcome": "probe-exit-zero" if exit_status == 0 else "probe-failed",
               "reason": "probe-timeout" if timed_out else
               "probe-exit-zero" if exit_status == 0 else "probe-exit-nonzero",
               "environment": {"ld_library_path_was_set": True, "loader_variables_set": [],
                               "cuda_visible_devices_set": True},
               "stage_manifest_sha256": "0" * 64, "probe_sha256": "1" * 64,
               "discovery": {"exit_status": 0, "timed_out": False, "stray_bytes": 0,
                             "result_sha256": sha(result_bytes), "decision": result["decision"]},
               "preflight": {"status": "pass", "failed": []},
               "icd_library": {"status": "pass", "reason": "present",
                               "realpath": "/usr/lib64/libGLX_nvidia.so.0", "package": None},
               "probe": {"launched": True, "exit_status": exit_status, "timed_out": timed_out,
                         "stdout_sha256": sha(stdout), "stdout_withheld": False,
                         "stderr_bytes": 0}}
        if not launched:
            run.update(stage="preflight", outcome="stopped", reason="decision-not-pass",
                       preflight={"status": "stop", "failed": ["decision-not-pass"]}, probe=None)
        if run_edit:
            run_edit(run)
        with tempfile.TemporaryDirectory() as out:
            os.mkdir(os.path.join(out, "e13a"))
            for name, data in (("run.json", json.dumps(run).encode()),
                               ("e13a/result.json", result_bytes),
                               ("probe.stdout", stdout if launched else None)):
                if data is not None:
                    with open(os.path.join(out, name), "wb") as f:
                        f.write(data)
            return assess.assess(out)

    def check(self, got, verdict, **gates):
        self.assertEqual(got["verdict"], verdict, got)
        for name, status in gates.items():
            self.assertEqual(got["gates"][name], status.replace("_", "-"), (name, got))


class Verdicts(Evidence):
    def test_complete_success(self):
        got = self.assess()
        self.check(got, "pass", discovery="pass", preflight="pass", hardware="pass",
                   egl_init="pass", gl_identity="pass", correctness="pass")
        self.assertFalse(got["gate3_enabled"])
        self.assertEqual(got["e13a_original_decision"], "inconclusive")

    def test_discovery_missing_or_denied_stops_at_gate_one(self):
        for decision in ("missing", "denied"):
            got = self.assess(result=discovery(decision), launched=False)
            self.check(got, "discovery-stop", discovery="fail", preflight="not_reached",
                       hardware="not_reached")
            self.assertEqual(got["reason"], "discovery-" + decision)

    def test_inconclusive_discovery_stops_without_becoming_a_verdict_on_it(self):
        got = self.assess(result=discovery("inconclusive"), launched=False)
        self.check(got, "inconclusive", discovery="inconclusive", preflight="not_reached",
                   hardware="not_reached")
        self.assertEqual(got["reason"], "discovery-inconclusive")

    def test_preflight_stop(self):
        def edit(run):
            run.update(reason="loader-variable-set",
                       preflight={"status": "stop", "failed": ["loader-variable-set"]})
        got = self.assess(launched=False, run_edit=edit)
        self.check(got, "preflight-stop", discovery="pass", preflight="fail",
                   hardware="not_reached")
        self.assertEqual(got["reason"], "loader-variable-set")

    def test_probe_launched_without_a_trusted_icd_library_is_inconclusive(self):
        for library in (None, {"status": "stop", "reason": "not root-owned"}):
            got = self.assess(run_edit=lambda run: run.update(icd_library=library))
            self.check(got, "inconclusive", preflight="inconclusive", hardware="not_reached")

    def test_wrong_gpu_is_a_hardware_stop(self):
        lines = GUARD[:11] + ["guard.vk_uuid_match=0", "guard.stop=vk-uuid", "probe.result=fail"]
        got = self.assess(lines, exit_status=1)
        self.check(got, "hardware-gate-stop", hardware="fail", egl_init="not_reached")
        self.assertEqual(got["reason"], "vk-uuid")

    def test_forbidden_environment_is_a_hardware_stop(self):
        lines = ["guard.args=ok", "guard.env_bad=DRI_PRIME", "guard.stop=env-forbidden",
                 "probe.result=fail"]
        self.check(self.assess(lines, exit_status=1), "hardware-gate-stop", hardware="fail")

    def test_egl_initialization_failure(self):
        got = self.assess(render_failure("egl_initialize", "egl_device_matches"), 1)
        self.check(got, "egl-init-failed", hardware="pass", egl_init="fail",
                   gl_identity="not_reached", correctness="not_reached")

    def test_software_fallback_fails_identity_not_correctness(self):
        lines = render_failure("gl_renderer", "gl_renderer", "llvmpipe (LLVM 19.1, 256 bits)")
        self.check(self.assess(lines, 1), "gl-identity-failed", egl_init="pass",
                   gl_identity="fail", correctness="not_reached")

    def test_gl_uuid_mismatch(self):
        lines = render_failure("gl_uuid_mismatch", "uuid_match", "false")
        self.check(self.assess(lines, 1), "gl-identity-failed", gl_identity="fail")

    def test_wrong_pixel_fails_correctness(self):
        lines = render_failure("gl_draw_readback", "inside_actual", "17,34,51,255")
        self.check(self.assess(lines, 1), "correctness-failed", gl_identity="pass",
                   correctness="fail")

    def test_bounded_wait_expiry_is_inconclusive(self):
        lines = render_failure("gl_draw_wait", "clear_actual")
        self.check(self.assess(lines, 1), "inconclusive", gl_identity="pass",
                   correctness="inconclusive")


class Replay(Evidence):
    """A pass claimed by the probe is re-derived from the reported values."""

    def test_reported_pass_with_contradicting_values_is_inconclusive(self):
        for key, value in (("clear_actual", "17,34,51,254"), ("inside_actual", "17,34,51,255"),
                           ("outside_actual", "204,153,102,255"),
                           ("inside_expected", "17,34,51,255"), ("negative_match", "true"),
                           ("uuid_match", "false"), ("egl_device_matches", "2"),
                           ("gl_renderer", "llvmpipe (LLVM 19.1, 256 bits)"),
                           ("gl_renderer", "zink Vulkan 1.4(llvmpipe (MESA_LLVMPIPE))")):
            lines = ["render.%s=%s" % (key, value) if line.startswith("render.%s=" % key)
                     else line for line in SUCCESS]
            self.assertEqual(self.assess(lines)["verdict"], "inconclusive", (key, value))

    def test_missing_duplicated_or_extra_line_is_inconclusive(self):
        for lines in (SUCCESS[:20] + SUCCESS[21:], SUCCESS[:5] + SUCCESS[4:],
                      SUCCESS + ["render.extra=1"], SUCCESS[:-1],
                      [line for line in SUCCESS if line != "guard.selection=pass"]):
            self.assertEqual(self.assess(lines)["verdict"], "inconclusive")

    def test_exit_status_must_agree_with_transcript(self):
        self.check(self.assess(SUCCESS, exit_status=1), "inconclusive")
        self.check(self.assess(render_failure("gl_uuid_mismatch", "uuid_match", "false"), 0),
                   "inconclusive")


class Interrupted(Evidence):
    def test_timeout_keeps_finished_gates_only(self):
        lines = SUCCESS[:len(GUARD) + 2]
        got = self.assess(lines, exit_status=-9, timed_out=True)
        self.check(got, "inconclusive", hardware="pass", egl_init="inconclusive",
                   gl_identity="not_reached")

    def test_crash_during_hardware_gate_with_partial_line(self):
        got = self.assess(GUARD[:6], exit_status=-11, tail="\nguard.vk_dev")
        self.check(got, "inconclusive", hardware="inconclusive", egl_init="not_reached")

    def test_stdout_hash_mismatch(self):
        def edit(run):
            run["probe"]["stdout_sha256"] = "2" * 64
        self.check(self.assess(run_edit=edit), "inconclusive", hardware="inconclusive")

    def test_discovery_result_hash_mismatch(self):
        def edit(run):
            run["discovery"]["result_sha256"] = "2" * 64
        self.check(self.assess(run_edit=edit), "inconclusive", discovery="inconclusive",
                   hardware="not_reached")

    def test_killed_run_leaves_incomplete(self):
        def edit(run):
            run.update(stage="discovery", outcome="incomplete", preflight=None, probe=None)
        self.check(self.assess(launched=False, run_edit=edit), "inconclusive")

    def test_withheld_stdout(self):
        def edit(run):
            run["probe"].update(stdout_withheld=True, stdout_sha256=None)
        self.check(self.assess(run_edit=edit), "inconclusive", hardware="inconclusive")

    def test_absent_or_malformed_run_record(self):
        with tempfile.TemporaryDirectory() as out:
            self.check(assess.assess(out), "inconclusive", discovery="inconclusive")
            with open(os.path.join(out, "run.json"), "w") as f:
                f.write("[]")
            self.check(assess.assess(out), "inconclusive", discovery="inconclusive")


if __name__ == "__main__":
    unittest.main()
