#!/usr/bin/env python3
"""E13r: repeat the frozen E13a discovery without LD_LIBRARY_PATH, then, only if every
gate passes, launch ./probe once.

    env -u LD_LIBRARY_PATH python3 -B run.py OUT set|unset      (protocol: ../TRANSLATED.md)

The last argument says whether the caller's environment had LD_LIBRARY_PATH. It must be
removed before this interpreter starts, because the loader reads it only then and this
process loads libcuda to re-derive the GPU identity.

OUT must not exist. It receives run.json (gates and outcome, rewritten after every stage,
so a killed run reads "incomplete"), e13a/result.json and probe.stdout. Raw stderr stays
in private.* files beside this script. Nothing is printed.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(os.path.dirname(HERE), "zink")
E13A_FILES = ("ZINK.md", "zink/job.sh", "zink/run.py", "zink/device.py", "zink/libraries.py")
DISCOVERY_TIMEOUT_S = 100
PROBE_TIMEOUT_S = 90
EGL_MANIFEST = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
VK_ICD = "/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json"
# Added to the probe's environment only.
PROBE_ENV = {"MESA_LOADER_DRIVER_OVERRIDE": "zink",
             "__EGL_VENDOR_LIBRARY_FILENAMES": EGL_MANIFEST,
             "VK_DRIVER_FILES": VK_ICD}
# Anything that could preload code, redirect a graphics loader or select another GPU
# (DRI_PRIME, __NV_PRIME_RENDER_OFFLOAD, ...). job.sh refuses the same.
LOADER_NAMES = ("LD_PRELOAD", "LD_AUDIT")
LOADER_PREFIXES = ("VK_", "__VK_", "__EGL_", "__GLX_", "__NV_", "EGL_", "MESA_", "GALLIUM_",
                   "LIBGL_", "GBM_", "ZINK_", "DRI_")


def frozen(name):
    """A module of the unchanged E13a code, under a name that cannot clash with this one."""
    spec = importlib.util.spec_from_file_location("e13a_" + name,
                                                  os.path.join(FROZEN, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assigned_node():
    """(major, minor) of the allocated GPU's render node, by E13a's identity gates."""
    device = frozen("device")
    host, evidence = device.Host(), {}
    token = device.allocation(host.environ, evidence)
    bdf = device.identity(host, token, evidence)
    directory = "%s/%s" % (device.PCI_ROOT, bdf)
    device.verify_pci(host, directory, evidence)
    rdev = device.render_node(host, bdf, directory, {})[1]
    return os.major(rdev), os.minor(rdev)


def read(path):
    with open(path, "rb") as f:
        return f.read()


def digest(path):
    return hashlib.sha256(read(path)).hexdigest()


def unchanged(root):
    """The E13a files are byte-identical to what attempt 1 recorded before submission."""
    recorded = {}
    for line in read(os.path.join(root, "zink/data/e13a-attempt1/manifest.sha256")).splitlines():
        value, name = line.decode("ascii").split()
        recorded[name] = value
    return all(recorded.get(name) == digest(os.path.join(root, name)) for name in E13A_FILES)


def probe_hash(work):
    """The probe's hash if it is the binary recorded after the login build, else None."""
    try:
        recorded = read(os.path.join(work, "probe.sha256")).split()[0].decode("ascii")
        actual = digest(os.path.join(work, "probe"))
    except (OSError, IndexError, UnicodeError):
        return None
    return actual if actual == recorded else None


def icd_library(path, root="/", run=None):
    """Trust record of the library the NVIDIA ICD manifest selects. E13a checked only the
    manifest. The library and every directory above it must be system-owned and not
    group/world writable; the owning package is recorded but not required (site driver)."""
    libraries = frozen("libraries")
    run = run or libraries._run
    system = libraries._System(root, run)
    found = {"status": "stop", "reason": "", "realpath": None, "package": None}
    if not (path and os.path.isabs(path)):
        found["reason"] = "not an absolute path"
        return found
    entry = system.inspect(path)
    real = found["realpath"] = entry.get("realpath")
    if entry["status"] != "pass":
        found["reason"] = entry["reason"]
        return found
    if not (os.path.dirname(real) == libraries.LIB_DIR
            and os.path.basename(real).startswith("libGLX_nvidia.so")):
        found["reason"] = "not the system NVIDIA library"
        return found
    current = system.host(real)
    while current != system.root:
        current = os.path.dirname(current)
        info = os.stat(current)
        if info.st_uid != system.owner or info.st_mode & 0o022:
            found["reason"] = "a parent directory is not system-owned or is group/world writable"
            return found
    try:
        owner = run(["/usr/bin/rpm", "-qf", "--qf", "%{NAME} %{VERSION}-%{RELEASE} %{ARCH}\n",
                     system.host(real)])
        found["package"] = owner.stdout.strip() if owner.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    found.update(status="pass", reason="trusted")
    return found


def execute(argv, env, cwd, stdout, stderr, timeout):
    """(exit status or None, timed out). Output goes to new private files, never a pipe,
    so a surviving grandchild cannot hold this process open."""
    with open(stdout, "wb") as out, open(stderr, "wb") as err:
        try:
            done = subprocess.run(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                                  stderr=out if stderr == stdout else err, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, True
    return done.returncode, False


def preflight(result, environ, loader_variables):
    """Names of the failed launch gates, in protocol order."""
    device, libraries = result.get("device", {}), result.get("libraries", {})
    evidence = libraries.get("evidence", {})

    def manifest(key, path, library):
        return any(entry.get("path") == path and entry.get("status") == "pass"
                   and os.path.basename(entry.get("library_path") or "").startswith(library)
                   for entry in evidence.get(key, ()))

    gates = (
        ("decision-not-pass", result.get("decision") == "pass"),
        ("identity-unverified", device.get("identity_verified") is True),
        ("device-not-pass", device.get("status") == "pass"),
        ("libraries-not-pass", libraries.get("status") == "pass"),
        ("mesa-egl-manifest-missing", manifest("egl_manifests", EGL_MANIFEST, "libEGL_mesa.so")),
        ("nvidia-vulkan-icd-missing", manifest("vulkan_icds", VK_ICD, "libGLX_nvidia.so")),
        ("loader-variable-set", not loader_variables),
        ("cuda-visible-devices-unset", "CUDA_VISIBLE_DEVICES" in environ),
    )
    return [name for name, passed in gates if not passed]


def collect(root, out, environ, library_path_was_set, node, icd=icd_library):
    work = os.path.join(root, "translated")
    loader = sorted(name for name in environ
                    if name in LOADER_NAMES or name.startswith(LOADER_PREFIXES))
    record = {
        "study": "e13r", "schema": 1, "stage": "start", "outcome": "incomplete", "reason": "",
        "environment": {"ld_library_path_was_set": library_path_was_set,
                        "loader_variables_set": loader,
                        "cuda_visible_devices_set": "CUDA_VISIBLE_DEVICES" in environ},
        "stage_manifest_sha256": None, "probe_sha256": None,
        "discovery": None, "icd_library": None, "preflight": None, "probe": None}
    os.mkdir(out, 0o700)

    def save():
        path = os.path.join(out, "run.json")
        with open(path + ".tmp", "w") as f:
            f.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
        os.replace(path + ".tmp", path)
        return record

    def end(reason, outcome="stopped"):
        record.update(outcome=outcome, reason=reason)
        return save()

    save()
    try:
        if "LD_LIBRARY_PATH" in environ:
            return end("parent-library-path-set")
        record["stage_manifest_sha256"] = digest(os.path.join(root, "manifest.sha256"))
        if not unchanged(root):
            return end("e13a-files-changed")
        record["probe_sha256"] = probe_hash(work)
        if record["probe_sha256"] is None:
            return end("probe-missing-or-changed")

        record["stage"] = "discovery"
        save()
        stray = os.path.join(work, "private.discovery.log")
        zink = os.path.join(root, "zink")
        status, timed_out = execute(
            [sys.executable, "-E", "-s", "-B", os.path.join(zink, "run.py"),
             os.path.join(out, "e13a")], environ, zink, stray, stray, DISCOVERY_TIMEOUT_S)
        found = record["discovery"] = {
            "exit_status": status, "timed_out": timed_out,
            "stray_bytes": os.path.getsize(stray), "result_sha256": None, "decision": None}
        if timed_out:
            return end("discovery-timeout")
        if status != 0:
            return end("discovery-exit-nonzero")
        try:
            raw = read(os.path.join(out, "e13a", "result.json"))
            result = json.loads(raw.decode("utf-8"))
            decision = result["decision"]
        except (OSError, ValueError, KeyError, TypeError):
            return end("discovery-no-result")
        found.update(result_sha256=hashlib.sha256(raw).hexdigest(), decision=decision)

        record["stage"] = "preflight"
        failed = preflight(result, environ, loader)
        if not failed:
            selected = next(entry["library_path"]
                            for entry in result["libraries"]["evidence"]["vulkan_icds"]
                            if entry.get("path") == VK_ICD)
            record["icd_library"] = icd(selected)
            if record["icd_library"]["status"] != "pass":
                failed = ["nvidia-icd-library-untrusted"]
        if not failed:
            try:
                major, minor = node()
            except Exception:  # redaction boundary: messages may carry identifiers
                failed = ["render-node-rederivation-failed"]
        record["preflight"] = {"status": "stop" if failed else "pass", "failed": failed}
        if failed:
            return end(failed[0])

        record["stage"] = "probe"
        probe = record["probe"] = {
            "launched": True, "exit_status": None, "timed_out": False, "stdout_sha256": None,
            "stdout_withheld": False, "stderr_bytes": 0}
        save()
        stdout, stderr = (os.path.join(work, "private.probe." + kind) for kind in ("out", "err"))
        probe["exit_status"], probe["timed_out"] = execute(
            [os.path.join(work, "probe"), str(major), str(minor)], dict(environ, **PROBE_ENV),
            work, stdout, stderr, PROBE_TIMEOUT_S)
        probe["stderr_bytes"] = os.path.getsize(stderr)
        raw = read(stdout)
        probe["stdout_withheld"] = frozen("run").leaks(raw.decode("utf-8", "replace"))
        if not probe["stdout_withheld"]:
            with open(os.path.join(out, "probe.stdout"), "xb") as f:
                f.write(raw)
            probe["stdout_sha256"] = hashlib.sha256(raw).hexdigest()
        record["stage"] = "complete"
        if probe["timed_out"]:
            return end("probe-timeout", "probe-failed")
        if probe["stdout_withheld"]:
            return end("probe-stdout-withheld", "probe-failed")
        if probe["exit_status"] != 0:
            return end("probe-exit-nonzero", "probe-failed")
        return end("probe-exit-zero", "probe-exit-zero")
    except Exception as error:  # redaction boundary
        record["error_type"] = type(error).__name__
        return end("internal-error")


def main(argv):
    if len(argv) != 3 or argv[2] not in ("set", "unset"):
        sys.exit("usage: run.py OUT set|unset")
    out = os.path.abspath(argv[1])
    if os.path.lexists(out):
        sys.exit("OUT exists")  # before any discovery
    os.umask(0o077)
    record = collect(os.path.dirname(HERE), out, dict(os.environ), argv[2] == "set",
                     assigned_node)
    sys.exit(1 if record["reason"] == "internal-error" else 0)


if __name__ == "__main__":
    main(sys.argv)
