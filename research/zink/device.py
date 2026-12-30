"""E13a: identify the one allocated GPU and open its DRM render node, nothing else.

discover() returns redacted findings: no UUID, bus address, device minor or path. The only
device node it touches is the one sysfs attributes to the CUDA-visible GPU, and only after
CUDA, nvidia-smi and sysfs agree on that GPU's identity. It opens and closes the node and
issues no ioctl. "missing" is a statement about the namespace this process can see.
"""

import csv
import ctypes
import errno
import os
import re
import stat
import subprocess
import uuid

PCI_ROOT = "/sys/bus/pci/devices"
CLASS_DRM = "/sys/class/drm"
RENDER = re.compile(r"renderD[0-9]+")
QUERY = "uuid,pci.bus_id,name,driver_version,mig.mode.current"
DENIED = (errno.EACCES, errno.EPERM)


class CudaError(Exception):
    pass


class Stop(Exception):
    def __init__(self, status, reason):
        super().__init__(status, reason)
        self.status, self.reason = status, reason


class Host:
    """The process's view of the machine."""

    environ = os.environ
    stat = staticmethod(os.stat)
    lstat = staticmethod(os.lstat)
    fstat = staticmethod(os.fstat)
    listdir = staticmethod(os.listdir)
    readlink = staticmethod(os.readlink)
    open = staticmethod(os.open)
    close = staticmethod(os.close)

    def __init__(self, load=ctypes.CDLL):
        self._load = load

    def read(self, path):
        with open(path, encoding="ascii") as handle:
            return handle.read()

    def cuda_identity(self):
        """(visible device count, full UUID, PCI bus id); the last two only if count is 1."""
        cuda = self._load("libcuda.so.1")

        def ok(result):
            if result:
                raise CudaError(result)

        count, ordinal = ctypes.c_int(), ctypes.c_int()
        ok(cuda.cuInit(0))
        ok(cuda.cuDeviceGetCount(ctypes.byref(count)))
        if count.value != 1:
            return count.value, None, None
        raw, bus = (ctypes.c_ubyte * 16)(), ctypes.create_string_buffer(32)
        ok(cuda.cuDeviceGet(ctypes.byref(ordinal), 0))
        ok(cuda.cuDeviceGetUuid_v2(raw, ordinal))
        ok(cuda.cuDeviceGetPCIBusId(bus, len(bus), ordinal))
        return 1, "GPU-%s" % uuid.UUID(bytes=bytes(raw)), bus.value.decode("ascii")

    def smi(self, gpu):
        return subprocess.run(
            ["nvidia-smi", "-i", gpu, "--query-gpu=" + QUERY, "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True,
            timeout=30, check=True).stdout


def normalize_bdf(text):
    """sysfs spelling of a PCI address (CUDA and NVML pad the domain differently), or None."""
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", text)
    if not match:
        return None
    domain, bus, slot, function = match.groups()
    return "%04x:%s:%s.%s" % (int(domain, 16), bus.lower(), slot.lower(), function)


def allocation(environ, evidence):
    """E12's gates. Returns the CUDA visibility token."""
    jobs = environ.get("SLURM_JOB_GPUS")
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    job_ok = jobs is not None and re.fullmatch(r"[0-9]+", jobs) is not None
    kind = "unset" if visible is None else "invalid"
    if visible is not None and re.fullmatch(r"[0-9]+", visible):
        kind = "single-index"
    elif visible is not None and re.fullmatch(r"GPU-[0-9a-f-]+", visible):
        kind = "single-uuid"
    evidence["allocation"] = {
        "job_gpus": "single-index" if job_ok else "unset" if jobs is None else "invalid",
        "cuda_visible": kind}
    if not job_ok or kind not in ("single-index", "single-uuid"):
        raise Stop("inconclusive", "allocation-gate")
    return visible


def identity(host, token, evidence):
    """PCI address of the single CUDA-visible GPU, confirmed by nvidia-smi as non-MIG."""
    try:
        count, gpu, bus = host.cuda_identity()
    except (OSError, AttributeError):
        raise Stop("inconclusive", "cuda-unavailable")
    except CudaError as error:
        evidence["cuda"] = {"error_code": error.args[0]}
        raise Stop("inconclusive", "cuda-error")
    found = evidence["cuda"] = {"device_count": count}
    if count != 1:
        raise Stop("inconclusive", "cuda-device-count")
    bdf = normalize_bdf(bus)
    matches = token == gpu if token.startswith("GPU-") else "not-applicable"
    found.update(uuid="obtained", pci_bus_id="obtained" if bdf else "invalid",
                 visibility_token_match=matches)
    if not bdf:
        raise Stop("inconclusive", "cuda-bus-id-invalid")
    if not matches:
        raise Stop("inconclusive", "visibility-uuid-mismatch")

    try:
        output = host.smi(gpu)
    except FileNotFoundError:
        raise Stop("inconclusive", "nvidia-smi-unavailable")
    except (OSError, subprocess.SubprocessError):
        raise Stop("inconclusive", "nvidia-smi-failed")
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise Stop("inconclusive", "nvidia-smi-unparsed")
    smi_gpu, smi_bus, model, driver, mig = (field.strip() for field in rows[0])
    found = evidence["nvidia_smi"] = {
        "uuid_match": smi_gpu.lower() == gpu.lower(),
        "pci_bus_id_match": normalize_bdf(smi_bus) == bdf,
        "mig": mig if mig in ("Disabled", "Enabled", "[N/A]") else "other",
        # Public product and version strings only; anything else is withheld.
        "gpu_model": model if re.fullmatch(r"(NVIDIA|Tesla|Quadro)[A-Za-z0-9 -]{0,40}", model)
        else "withheld",
        "driver_version": driver if re.fullmatch(r"[0-9]+(\.[0-9]+){1,3}", driver)
        else "withheld"}
    if not found["uuid_match"]:
        raise Stop("inconclusive", "nvidia-smi-uuid-mismatch")
    if not found["pci_bus_id_match"]:
        raise Stop("inconclusive", "nvidia-smi-bus-id-mismatch")
    if mig != "Disabled":
        raise Stop("inconclusive", "mig-not-disabled")
    return bdf


def verify_pci(host, device_dir, evidence):
    found = evidence["pci"] = {}
    try:
        directory = stat.S_ISDIR(host.stat(device_dir).st_mode)
        found["sysfs_dir"] = "directory" if directory else "not-directory"
        if not directory:
            raise Stop("inconclusive", "pci-sysfs-not-directory")
        vendor = host.read(device_dir + "/vendor").strip()
    except OSError as error:
        found["error"] = errno.errorcode.get(error.errno, "unknown")
        raise Stop("inconclusive", "pci-sysfs-uninspectable")
    found["vendor"] = "0x10de" if vendor == "0x10de" else "other"
    if vendor != "0x10de":
        raise Stop("inconclusive", "pci-vendor-not-nvidia")


def class_drm_view(host, bdf):
    """Whether /sys/class/drm attributes a render node to this GPU. Reads links only."""
    try:
        names = host.listdir(CLASS_DRM)
    except FileNotFoundError:
        # Absent only if the parent is readable and agrees.
        if "drm" in host.listdir(os.path.dirname(CLASS_DRM)):
            raise
        return "class-absent"
    for name in names:
        if not RENDER.fullmatch(name):
            continue
        try:
            target = host.readlink("%s/%s/device" % (CLASS_DRM, name))
        except FileNotFoundError:
            continue  # virtual device without a parent
        if os.path.basename(target) == bdf:
            return "match"
    return "no-match"


def render_node(host, bdf, device_dir, found):
    """(node name, st_rdev) that sysfs assigns to the GPU."""
    try:
        try:
            entries = host.listdir(device_dir + "/drm")
        except FileNotFoundError:
            entries = []
        names = [name for name in entries if RENDER.fullmatch(name)]
        found["sysfs_entries"] = len(names)
        if not names:
            view = found["class_drm"] = class_drm_view(host, bdf)
            if view == "match":
                raise Stop("inconclusive", "drm-sysfs-inconsistent")
            raise Stop("missing", "no-render-node-for-device")
        if len(names) > 1:
            raise Stop("inconclusive", "render-node-ambiguous")
        number = re.fullmatch(r"([0-9]+):([0-9]+)",
                              host.read("%s/drm/%s/dev" % (device_dir, names[0])).strip())
        found["sysfs_dev"] = "obtained" if number else "invalid"
        if not number:
            raise Stop("inconclusive", "drm-sysfs-uninspectable")
    except OSError as error:
        found["error"] = errno.errorcode.get(error.errno, "unknown")
        raise Stop("inconclusive", "drm-sysfs-uninspectable")
    return names[0], os.makedev(int(number.group(1)), int(number.group(2)))


def open_node(host, name, rdev, found):
    path = "/dev/dri/" + name

    def matches(info):
        return stat.S_ISCHR(info.st_mode) and info.st_rdev == rdev

    try:
        info = host.lstat(path)
    except OSError as error:
        found["lstat"] = errno.errorcode.get(error.errno, "unknown")
        if error.errno == errno.ENOENT:
            raise Stop("missing", "render-node-absent-in-dev")
        if error.errno in DENIED:
            raise Stop("denied", "render-node-access-denied")
        raise Stop("inconclusive", "render-node-uninspectable")
    found["lstat"] = "match" if matches(info) else "mismatch"
    if not matches(info):
        raise Stop("inconclusive", "render-node-mismatch")
    try:
        fd = host.open(path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError as error:
        found["open"] = errno.errorcode.get(error.errno, "unknown")
        if error.errno in DENIED:
            raise Stop("denied", "render-node-access-denied")
        raise Stop("inconclusive", "render-node-open-failed")
    found["open"] = "ok"
    try:
        found["fstat_match"] = matches(host.fstat(fd))
    except OSError:
        raise Stop("inconclusive", "render-node-uninspectable")
    finally:
        host.close(fd)
    if not found["fstat_match"]:
        raise Stop("inconclusive", "render-node-mismatch")


def discover(host=None):
    """JSON-ready dict: status pass|missing|denied|inconclusive, reason, identity_verified,
    evidence (one entry per stage reached; a stage that was not reached has none)."""
    host = host or Host()
    evidence = {}
    verified = False
    try:
        token = allocation(host.environ, evidence)
        bdf = identity(host, token, evidence)
        device_dir = "%s/%s" % (PCI_ROOT, bdf)
        verify_pci(host, device_dir, evidence)
        verified = True
        found = evidence["render_node"] = {}
        name, rdev = render_node(host, bdf, device_dir, found)
        open_node(host, name, rdev, found)
        status, reason = "pass", "assigned-render-node-opened"
    except Stop as stop:
        status, reason = stop.status, stop.reason
    except Exception as error:  # redaction boundary: messages may carry identifiers
        evidence["error_type"] = type(error).__name__
        status, reason = "inconclusive", "internal-error"
    return {"status": status, "reason": reason, "identity_verified": verified,
            "evidence": evidence}
