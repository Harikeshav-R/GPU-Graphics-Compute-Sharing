#!/usr/bin/env python3
"""E13r/E13b: judge the fetched job evidence offline (protocol: ../TRANSLATED.md).

    python3 -B assess.py EVIDENCE_DIR      (the job's translated/out/)

Prints one JSON object. Nothing the job reported as passing is taken on its word: hashes,
line order, exit status, identity values and pixel readbacks are checked again here.
Anything absent, interrupted or self-contradictory is inconclusive, never pass or fail.
"""
import hashlib
import json
import os
import sys

GATES = ("discovery", "preflight", "hardware", "egl_init", "gl_identity", "correctness")
VERDICTS = {"hardware": "hardware-gate-stop", "egl_init": "egl-init-failed",
            "gl_identity": "gl-identity-failed", "correctness": "correctness-failed"}
# Probe lines in print order, each with the value(s) a passing run must report.
BIT = ("0", "1")
GUARD = (
    ("args", "ok"), ("env", "ok"), ("cuda_device_count", "1"), ("cuda_uuid", "obtained"),
    ("pci_vendor", "nvidia"), ("render_node", "match"), ("vk_device_count", "1"),
    ("vk_vendor_nvidia", "1"), ("vk_driver_nvidia_proprietary", "1"),
    ("vk_device_non_cpu", "1"), ("vk_model_a100", "1"), ("vk_uuid_match", "1"),
    ("vk_drm", ("match", "not-advertised")), ("vk_external_memory_fd", BIT),
    ("vk_compute_only_family", BIT), ("vk_nv_cuda_kernel_launch", BIT), ("selection", "pass"))
CLEAR = "17,34,51,255"
TRIANGLE = "204,153,102,255"


def zink_on_a100(renderer):
    return (renderer.startswith("zink ") and "NVIDIA_PROPRIETARY" in renderer
            and "A100" in renderer and "llvmpipe" not in renderer)


def device_count(value):
    return value.isdigit() and int(value) >= 1


# gate, key, required value (string, tuple of strings, or predicate)
RENDER = (
    ("egl_init", "egl_devices", device_count),
    ("egl_init", "egl_device_matches", "1"),
    ("egl_init", "egl_vendor", "Mesa Project"),
    ("egl_init", "egl_version", bool),
    ("gl_identity", "gl_vendor", "Mesa"),
    ("gl_identity", "gl_renderer", zink_on_a100),
    ("gl_identity", "gl_version", lambda v: "Mesa" in v),
    ("gl_identity", "gl_ext_memory_object", "true"),
    ("gl_identity", "gl_ext_memory_object_fd", ("true", "false")),
    ("gl_identity", "uuid_match", "true"),
    ("correctness", "clear_expected", CLEAR),
    ("correctness", "clear_actual", CLEAR),
    ("correctness", "inside_xy", "32,24"),
    ("correctness", "inside_expected", TRIANGLE),
    ("correctness", "inside_actual", TRIANGLE),
    ("correctness", "outside_xy", "4,4"),
    ("correctness", "outside_expected", CLEAR),
    ("correctness", "outside_actual", CLEAR),
    ("correctness", "negative_expected", CLEAR),
    ("correctness", "negative_match", "false"),
    ("correctness", "status", "pass"))
# render.fail token -> gate it stops at
FAILS = dict(
    [(t, "egl_init") for t in (
        "egl_client_extensions", "egl_device_entrypoints", "egl_query_devices",
        "egl_device_match", "egl_display", "egl_initialize", "egl_strings", "egl_vendor",
        "egl_surfaceless", "egl_bind_api", "egl_config", "egl_context", "egl_make_current")]
    + [(t, "gl_identity") for t in (
        "gl_strings", "gl_renderer", "gl_not_mesa", "gl_memory_object", "gl_uuid_entrypoint",
        "gl_uuid_count", "gl_uuid_query", "gl_uuid_mismatch")]
    + [(t, "correctness") for t in (
        "gl_framebuffer", "gl_clear_wait", "gl_clear_error", "gl_clear_readback",
        "gl_shader_compile", "gl_program_link", "gl_draw_wait", "gl_draw_error",
        "gl_draw_readback", "gl_negative_control")])
# A wait that expired observed no result, right or wrong.
NO_RESULT = ("gl_clear_wait", "gl_draw_wait")
# The probe could not run as designed; says nothing about the hardware.
HARNESS_STOPS = ("usage", "internal")


class Inconclusive(Exception):
    pass


def ok(value, want):
    if callable(want):
        return want(value)
    return value in want if isinstance(want, tuple) else value == want


def read(directory, name):
    try:
        with open(os.path.join(directory, name), "rb") as stream:
            return stream.read()
    except OSError:
        raise Inconclusive("unreadable:" + name)


def record(data, name, study):
    try:
        value = json.loads(data.decode("utf-8"))
    except ValueError:
        raise Inconclusive("malformed:" + name)
    if not isinstance(value, dict) or value.get("study") != study or value.get("schema") != 1:
        raise Inconclusive("malformed:" + name)
    return value


def digest_matches(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise Inconclusive("hash-mismatch:" + name)


def discovery(directory, run, out):
    """Gate 1: the frozen E13a methods in a child without LD_LIBRARY_PATH."""
    info = run.get("discovery") or {}
    if info.get("exit_status") != 0 or info.get("timed_out") is not False:
        raise Inconclusive(run.get("reason") or "discovery-did-not-finish")
    data = read(directory, "e13a/result.json")
    digest_matches(data, info.get("result_sha256"), "e13a/result.json")
    result = record(data, "e13a/result.json", "e13a")
    decision = result.get("decision")
    if decision != info.get("decision") or decision not in (
            "pass", "missing", "denied", "inconclusive"):
        raise Inconclusive("discovery-decision-disagrees")
    out["discovery_decision"] = decision
    out["discovery_reason"] = result.get("reason")
    if decision == "pass":
        try:
            sound = (result["device"]["identity_verified"] is True
                     and result["device"]["status"] == "pass"
                     and result["libraries"]["status"] == "pass")
        except (KeyError, TypeError):
            sound = False
        if not sound:
            raise Inconclusive("discovery-pass-contradicts-inventories")
    return decision


def parse(data):
    """([(key, value)], whether the last line was complete)."""
    try:
        parts = data.decode("utf-8").split("\n")
    except UnicodeError:
        raise Inconclusive("malformed:probe.stdout")
    pairs = []
    for line in parts[:-1]:
        key, separator, value = line.partition("=")
        if not separator:
            raise Inconclusive("malformed:probe.stdout")
        pairs.append((key, value))
    return pairs, parts[-1] == ""


def take(pairs, keys):
    """Values of the longest prefix of pairs that follows keys in order."""
    values = []
    for (key, value), wanted in zip(pairs, keys):
        if key != wanted:
            break
        values.append(value)
    return values


def probe(pairs, complete, status, gates):
    """Set the four probe gates from the transcript; return (verdict, reason)."""
    interrupted = status is None or status < 0 or not complete
    guard = take(pairs, ["guard." + key for key, _ in GUARD])
    rest = pairs[len(guard):]
    passed = len(guard) == len(GUARD) and all(ok(v, w) for v, (_, w) in zip(guard, GUARD))
    if not passed:
        if rest[:1] and rest[0][0] == "guard.env_bad":
            rest = rest[1:]
        keys = [key for key, _ in rest]
        if keys == ["guard.stop", "probe.result"] and rest[1][1] == "fail":
            reason = rest[0][1]
            if status != (2 if reason == "usage" else 1) or not complete:
                raise Inconclusive("exit-status-contradicts-transcript")
            if reason in HARNESS_STOPS:
                raise Inconclusive(reason)
            gates["hardware"] = "fail"
            return VERDICTS["hardware"], reason
        gates["hardware"] = "inconclusive"
        raise Inconclusive("probe-interrupted" if interrupted and not rest
                           else "transcript-contradiction")

    values = take(rest, ["render." + key for _, key, _ in RENDER])
    trailer = rest[len(values):]
    seen = list(zip(values, RENDER))
    stopped = None
    if (len(trailer) == 4
            and [k for k, _ in trailer] == ["render.fail", "render.status", "probe.stop",
                                            "probe.result"]
            and [v for _, v in trailer[1:]] == ["fail", "render", "fail"]):
        token = trailer[0][1]
        stopped = FAILS.get(token)
        if stopped is None or status != 1 or not complete:
            gates["hardware"] = "pass"
            raise Inconclusive("transcript-contradiction")

    gates["hardware"] = "pass"
    # A gate counts as passed only when every one of its lines is present and right, and
    # the probe moved past it.
    for gate in ("egl_init", "gl_identity", "correctness"):
        required = [key for g, key, _ in RENDER if g == gate]
        have = [(value, want) for value, (g, _, want) in seen if g == gate]
        full = len(have) == len(required) and all(ok(v, w) for v, w in have)
        if gate == stopped:
            later = GATES[GATES.index(gate) + 1:]
            if any(g in later for _, (g, _, _) in seen):
                gates[gate] = "inconclusive"
                raise Inconclusive("transcript-contradiction")
            if token in NO_RESULT:
                gates[gate] = "inconclusive"
                return "inconclusive", token
            gates[gate] = "fail"
            return VERDICTS[gate], token
        if gate == "correctness":
            if full and trailer == [("probe.result", "pass")] and status == 0 and complete:
                gates[gate] = "pass"
                return "pass", "all-gates-passed"
        elif full:
            gates[gate] = "pass"
            continue
        gates[gate] = "inconclusive"
        cut_short = interrupted and not trailer
        raise Inconclusive("probe-interrupted" if cut_short else "transcript-contradiction")


def judge(directory, out):
    gates = out["gates"]
    gates["discovery"] = "inconclusive"
    run = record(read(directory, "run.json"), "run.json", "e13r")
    out["environment"] = run.get("environment")
    out["stage_manifest_sha256"] = run.get("stage_manifest_sha256")
    decision = discovery(directory, run, out)
    gates["discovery"] = {"pass": "pass", "inconclusive": "inconclusive"}.get(decision, "fail")
    if run.get("outcome") == "incomplete":
        raise Inconclusive("run-incomplete")
    if decision != "pass":
        # Inconclusive inventories show neither presence nor absence.
        verdict = "inconclusive" if decision == "inconclusive" else "discovery-stop"
        return verdict, "discovery-" + decision

    preflight = (run.get("preflight") or {}).get("status")
    if preflight == "stop":
        gates["preflight"] = "fail"
        return "preflight-stop", run.get("reason")
    if preflight != "pass":
        raise Inconclusive(run.get("reason") or "preflight-not-recorded")
    if (run.get("icd_library") or {}).get("status") != "pass":
        gates["preflight"] = "inconclusive"
        raise Inconclusive("icd-library-not-verified")
    gates["preflight"] = "pass"

    info = run.get("probe") or {}
    if info.get("launched") is not True:
        raise Inconclusive(run.get("reason") or "probe-not-launched")
    gates["hardware"] = "inconclusive"
    if info.get("stdout_withheld") is not False:
        raise Inconclusive("probe-stdout-withheld")
    data = read(directory, "probe.stdout")
    digest_matches(data, info.get("stdout_sha256"), "probe.stdout")
    pairs, complete = parse(data)
    status = None if info.get("timed_out") is not False else info.get("exit_status")
    try:
        return probe(pairs, complete, status, gates)
    except Inconclusive:
        if info.get("timed_out"):
            raise Inconclusive("probe-timeout")
        raise


def assess(directory):
    out = {"study": "e13r", "schema": 1,
           "gates": dict.fromkeys(GATES, "not-reached"),
           # Frozen and not revised by anything observed here.
           "e13a_original_decision": "inconclusive",
           "gate3_enabled": False,
           "not_shown": ["simultaneous execution", "unchanged CUDA programs",
                         "CUDA and GL reaching one VkDevice", "performance"]}
    try:
        out["verdict"], out["reason"] = judge(directory, out)
    except Inconclusive as error:
        out["verdict"], out["reason"] = "inconclusive", str(error)
    except (AttributeError, TypeError):  # a record of the wrong shape
        out["verdict"], out["reason"] = "inconclusive", "malformed-record"
    return out


def main(argv):
    if len(argv) != 2:
        sys.exit("usage: assess.py EVIDENCE_DIR")
    print(json.dumps(assess(argv[1]), indent=1, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv)
