#!/usr/bin/env python3
"""E14: one E13a discovery and the E13r launch gates, then ./probe (instance creation and
query only) once per cell of the 2x2x2x3 environment matrix, in a registered order. Each
child gets the assigned GPU's CUDA UUID as 16 raw bytes on a private stdin pipe. The first
child that does not return a valid row stops the matrix; a nonzero VkResult is data.

    env -u LD_LIBRARY_PATH E14_INHERITED_LIBRARY_PATH="$LD_LIBRARY_PATH" \\
        python3 -B run.py OUT                                  (protocol: ../INSTANCE.md)

The loader reads LD_LIBRARY_PATH only at process start, and this process loads libcuda, so
it runs without it; the inherited value is handed over under another name and given back to
the L=1 children only.

OUT must not exist. It receives run.json (rewritten after every stage and child, so a killed
run reads "incomplete") and e13a/result.json. Raw child output stays in private.* files
beside this script. Nothing is printed.
"""
import hashlib
import importlib.util
import itertools
import json
import os
import random
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Frozen E13r gates and helpers, and the analysis that defines a valid row.
translated = load("e13r_run", os.path.join(os.path.dirname(HERE), "translated", "run.py"))
assess = load("e14_assess", os.path.join(HERE, "assess.py"))

SEED = 1401
DEADLINE_S = 225  # inside job.sh's 240 s backstop
DISCOVERY_TIMEOUT_S = 90
PROBE_TIMEOUT_S = 15
GUARD_FAILED = 2  # probe exit status for a failed safety guard
INHERITED = "E14_INHERITED_LIBRARY_PATH"
EGL_MESA = translated.EGL_MANIFEST
EGL_NVIDIA = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
VK_ICD = translated.VK_ICD
EGL_LISTS = (None, EGL_MESA, EGL_MESA + ":" + EGL_NVIDIA)
DISPLAYS = ("DISPLAY", "WAYLAND_DISPLAY")
# Every variable an arm controls: removed from the base, then set per cell.
SELECTION = ("LD_LIBRARY_PATH", "VK_DRIVER_FILES", "MESA_LOADER_DRIVER_OVERRIDE",
             "__EGL_VENDOR_LIBRARY_FILENAMES") + DISPLAYS


def order():
    """The 24 (L, V, Z, E) cells in the preregistered order."""
    cells = sorted(itertools.product((0, 1), (0, 1), (0, 1), (0, 1, 2)))
    random.Random(SEED).shuffle(cells)
    return cells


def child_env(base, library_path, cell):
    L, V, Z, E = cell
    env = {name: value for name, value in base.items() if name not in SELECTION}
    env["VK_LOADER_DEBUG"] = "error,warn"
    for name, value in zip(SELECTION, (library_path if L else None, VK_ICD if V else None,
                                       "zink" if Z else None, EGL_LISTS[E])):
        if value is not None:
            env[name] = value
    return env


def classify(env, library_path):
    """Which value class each selection variable has in a child; never the value."""
    known = ({library_path: "inherited"}, {VK_ICD: "nvidia"}, {"zink": "zink"},
             {EGL_LISTS[1]: "mesa", EGL_LISTS[2]: "mesa+nvidia"})
    found = {name: "unset" if name not in env else names.get(env[name], "other")
             for name, names in zip(SELECTION, known)}
    found.update((name, "set" if name in env else "unset") for name in DISPLAYS)
    return found


def assigned_gpu():
    """(render major, minor, 16-byte CUDA UUID) of the allocated GPU, by E13a's identity
    gates and from the one CUDA query they make."""
    device = translated.frozen("device")
    host, evidence, seen = device.Host(), {}, []
    query = host.cuda_identity

    def remember():
        seen.append(query())
        return seen[-1]

    host.cuda_identity = remember
    token = device.allocation(host.environ, evidence)
    bdf = device.identity(host, token, evidence)
    directory = "%s/%s" % (device.PCI_ROOT, bdf)
    device.verify_pci(host, directory, evidence)
    rdev = device.render_node(host, bdf, directory, {})[1]
    return os.major(rdev), os.minor(rdev), uuid.UUID(seen[0][1][len("GPU-"):]).bytes


def launch(argv, secret, env, cwd, stdout, stderr, timeout):
    """(exit status or None, timed out). `secret` is all the child's stdin, over a pipe;
    output goes to new private files."""
    with open(stdout, "wb") as out, open(stderr, "wb") as err:
        try:
            done = subprocess.run(argv, input=secret, env=env, cwd=cwd, stdout=out,
                                  stderr=err, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, True
    return done.returncode, False


def rejection(row):
    """Why the matrix must stop after this child, or None. A nonzero VkResult is not a
    reason: the row is data."""
    if row["timed_out"]:
        return "probe-timeout"
    status = row["exit_status"]
    if status:
        if status < 0:
            return "probe-crashed"
        return "probe-guard-failed" if status == GUARD_FAILED else "probe-exit-nonzero"
    try:
        assess.check_row(row["index"], row)
    except (assess.Inconclusive, KeyError, TypeError):
        return "probe-invalid-row"
    return None


def egl_library(name, root="/", run=None):
    """Trust record of the library the NVIDIA EGL manifest names, resolved in /usr/lib64."""
    libraries = translated.frozen("libraries")
    system = libraries._System(root, run or libraries._run)
    entry = system.library(os.path.join(libraries.LIB_DIR, os.path.basename(name)))
    trusted = entry["status"] == "pass" and os.path.dirname(entry["realpath"]) == libraries.LIB_DIR
    return {"status": "pass" if trusted else "stop",
            "reason": "trusted" if trusted else entry["reason"],
            "realpath": entry.get("realpath"), "package": entry.get("package")}


def manifest_library(result, key, path, prefix):
    """library_path of the trusted manifest at `path` selecting a `prefix` library, or None."""
    for entry in result.get("libraries", {}).get("evidence", {}).get(key, ()):
        library = entry.get("library_path") or ""
        if (entry.get("path") == path and entry.get("status") == "pass"
                and os.path.basename(library).startswith(prefix)):
            return library
    return None


def parse(raw):
    try:
        row = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def collect(root, out, environ, library_path, gpu=assigned_gpu, icd=translated.icd_library,
            egl=egl_library, probe_timeout=None, clock=time.monotonic):
    deadline = clock() + DEADLINE_S
    probe_timeout = probe_timeout or PROBE_TIMEOUT_S
    work = os.path.join(root, "instance")
    zink = os.path.join(root, "zink")
    loader = sorted(name for name in environ if name in translated.LOADER_NAMES
                    or name.startswith(translated.LOADER_PREFIXES))
    record = {
        "study": "e14", "schema": 1, "stage": "start", "outcome": "incomplete", "reason": "",
        "seed": SEED, "order": order(), "rows": [],
        "environment": {
            "ld_library_path_was_set": bool(library_path),
            "vk_driver_files_was_set": "VK_DRIVER_FILES" in environ,
            "mesa_override_was_set": "MESA_LOADER_DRIVER_OVERRIDE" in environ,
            "egl_vendor_filenames_was_set": "__EGL_VENDOR_LIBRARY_FILENAMES" in environ,
            "display_was_set": "DISPLAY" in environ,
            "wayland_display_was_set": "WAYLAND_DISPLAY" in environ,
            "loader_variables_set": loader,
            "cuda_visible_devices_set": "CUDA_VISIBLE_DEVICES" in environ},
        "base_revision": None, "stage_manifest_sha256": None, "probe_sha256": None,
        "discovery": None, "libraries_trust": None, "preflight": None}
    os.mkdir(out, 0o700)

    def save():
        path = os.path.join(out, "run.json")
        with open(path + ".tmp", "w") as f:
            f.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
        os.replace(path + ".tmp", path)
        return json.loads(json.dumps(record))

    def end(reason, outcome="stopped"):
        record.update(outcome=outcome, reason=reason)
        return save()

    save()
    try:
        if "LD_LIBRARY_PATH" in environ:
            return end("parent-library-path-set")
        record["base_revision"] = translated.read(
            os.path.join(root, "base-revision")).decode("ascii").strip()
        record["stage_manifest_sha256"] = translated.digest(os.path.join(root, "manifest.sha256"))
        if not translated.unchanged(root):
            return end("e13a-files-changed")
        frozen_run = translated.read(os.path.join(
            root, "translated/data/e13r-attempt1/manifest.sha256")).decode("ascii")
        if "%s  translated/run.py" % translated.digest(
                os.path.join(root, "translated/run.py")) not in frozen_run.splitlines():
            return end("e13r-harness-changed")
        record["probe_sha256"] = translated.probe_hash(work)
        if record["probe_sha256"] is None:
            return end("probe-missing-or-changed")

        record["stage"] = "discovery"
        save()
        base = {name: value for name, value in environ.items() if name not in DISPLAYS}
        stray = os.path.join(work, "private.discovery.log")
        status, timed_out = translated.execute(
            [sys.executable, "-E", "-s", "-B", os.path.join(zink, "run.py"),
             os.path.join(out, "e13a")], base, zink, stray, stray, DISCOVERY_TIMEOUT_S)
        found = record["discovery"] = {
            "exit_status": status, "timed_out": timed_out,
            "stray_bytes": os.path.getsize(stray), "result_sha256": None, "decision": None}
        if timed_out:
            return end("discovery-timeout")
        if status != 0:
            return end("discovery-exit-nonzero")
        try:
            raw = translated.read(os.path.join(out, "e13a", "result.json"))
            result = json.loads(raw.decode("utf-8"))
            decision = result["decision"]
        except (OSError, ValueError, KeyError, TypeError):
            return end("discovery-no-result")
        found.update(result_sha256=hashlib.sha256(raw).hexdigest(), decision=decision)

        record["stage"] = "preflight"
        failed = translated.preflight(result, environ, loader)
        nvidia_egl = manifest_library(result, "egl_manifests", EGL_NVIDIA, "libEGL_nvidia.so")
        if nvidia_egl is None:
            failed.append("nvidia-egl-manifest-missing")
        if not library_path:
            failed.append("library-path-not-inherited")
        if not failed:
            record["libraries_trust"] = {
                "vulkan_nvidia": icd(manifest_library(result, "vulkan_icds", VK_ICD,
                                                      "libGLX_nvidia")),
                "egl_nvidia": egl(nvidia_egl)}
            failed = ["%s-library-untrusted" % label for label, key in
                      (("nvidia-icd", "vulkan_nvidia"), ("nvidia-egl", "egl_nvidia"))
                      if record["libraries_trust"][key]["status"] != "pass"]
        if not failed:
            try:
                major, minor, identity = gpu()
                if len(identity) != 16:
                    raise ValueError
            except Exception:  # redaction boundary: messages may carry identifiers
                failed = ["assigned-gpu-rederivation-failed"]
        record["preflight"] = {"status": "stop" if failed else "pass", "failed": failed}
        if failed:
            return end(failed[0])

        record["stage"] = "probe"
        save()
        leaks = translated.frozen("run").leaks
        for index, cell in enumerate(record["order"]):
            if clock() + probe_timeout > deadline:
                return end("budget-exhausted")
            env = child_env(base, library_path, cell)
            stdout, stderr = (os.path.join(work, "private.probe.%02d.%s" % (index, kind))
                              for kind in ("out", "err"))
            status, timed_out = launch(
                [os.path.join(work, "probe")] + [str(value) for value in (*cell, major, minor)],
                identity, env, work, stdout, stderr, probe_timeout)
            raw, log = translated.read(stdout), translated.read(stderr)
            withheld = leaks(raw.decode("utf-8", "replace"))
            row = dict(zip("LVZE", cell))
            row.update(
                index=index, env=classify(env, library_path), exit_status=status,
                timed_out=timed_out, stderr_bytes=len(log),
                loader_log={"errors": log.count(b"ERROR"), "warnings": log.count(b"WARNING")},
                stdout_withheld=withheld,
                stdout_sha256=None if withheld else hashlib.sha256(raw).hexdigest(),
                probe=None if withheld else parse(raw))
            record["rows"].append(row)
            save()
            stop = "probe-stdout-withheld" if withheld else rejection(row)
            if stop:
                return end(stop)
        record["stage"] = "complete"
        return end("all-rows-run", "complete")
    except Exception as error:  # redaction boundary
        record["error_type"] = type(error).__name__
        return end("internal-error")


def main(argv):
    if len(argv) != 2:
        sys.exit("usage: run.py OUT")
    out = os.path.abspath(argv[1])
    if os.path.lexists(out):
        sys.exit("OUT exists")  # before any discovery
    os.umask(0o077)
    environ = dict(os.environ)
    library_path = environ.pop(INHERITED, None)
    record = collect(os.path.dirname(HERE), out, environ, library_path)
    sys.exit(1 if record["reason"] == "internal-error" else 0)


if __name__ == "__main__":
    main(sys.argv)
