"""Device discovery against a fake host: no GPU, /sys or /dev access."""

import errno
import json
import os
import stat
import subprocess
import unittest
import uuid
from types import SimpleNamespace

import device

UUID = "GPU-01234567-89ab-cdef-0123-456789abcdef"
BDF = "0000:3b:00.0"
PCI = "/sys/bus/pci/devices/" + BDF
NODE = "/dev/dri/renderD129"
SMI_ROW = UUID + ", 00000000:3B:00.0, NVIDIA A100, 570.1, Disabled\n"


def oserr(code):
    return OSError(code, "private detail /users/somebody")


def char(major=226, minor=129, mode=stat.S_IFCHR):
    return SimpleNamespace(st_mode=mode, st_rdev=os.makedev(major, minor))


class FakeHost:
    """A one-GPU allocation that passes; tests override entries (exceptions are raised)."""

    def __init__(self):
        self.environ = {"SLURM_JOB_GPUS": "1", "CUDA_VISIBLE_DEVICES": "0"}
        self.identity = (1, UUID, "0000:3B:00.0")
        self.smi_row = SMI_ROW
        self.stats = {PCI: SimpleNamespace(st_mode=stat.S_IFDIR)}
        self.files = {PCI + "/vendor": "0x10de\n", PCI + "/drm/renderD129/dev": "226:129\n"}
        self.dirs = {PCI + "/drm": ["card1", "renderD129"], "/sys/class/drm": ["card0", "card1"],
                     "/sys/class": ["drm", "pci_bus"]}
        self.links = {}
        self.lstats = {NODE: char()}
        self.opened = char()
        self.fstats = char()
        self.calls = []

    def _get(self, value):
        if isinstance(value, BaseException):
            raise value
        return value

    def _lookup(self, table, path):
        return self._get(table.get(path, oserr(errno.ENOENT)))

    def cuda_identity(self):
        self.calls.append("cuda")
        return self._get(self.identity)

    def smi(self, gpu):
        self.calls.append(("smi", gpu))
        return self._get(self.smi_row)

    def stat(self, path):
        return self._lookup(self.stats, path)

    def lstat(self, path):
        self.calls.append(("lstat", path))
        return self._lookup(self.lstats, path)

    def read(self, path):
        return self._lookup(self.files, path)

    def listdir(self, path):
        return self._lookup(self.dirs, path)

    def readlink(self, path):
        return self._lookup(self.links, path)

    def open(self, path, flags):
        self.calls.append(("open", path, flags))
        self._get(self.opened)
        return 7

    def fstat(self, fd):
        return self._get(self.fstats)

    def close(self, fd):
        self.calls.append(("close", fd))


def opens(host):
    return [c for c in host.calls if c[0] == "open"]


class DiscoverTest(unittest.TestCase):
    def run_host(self, host, status, reason, verified=None):
        result = device.discover(host)
        self.assertEqual((result["status"], result["reason"]), (status, reason), result)
        if verified is None:
            verified = status != "inconclusive"
        self.assertIs(result["identity_verified"], verified)
        text = json.dumps(result)
        for secret in (UUID[4:], BDF, "3B:00", "renderD129", "/users/", "private detail"):
            self.assertNotIn(secret, text)
        return result

    def test_pass_opens_only_the_assigned_node_and_closes_it(self):
        host = FakeHost()
        result = self.run_host(host, "pass", "assigned-render-node-opened")
        self.assertEqual(opens(host), [("open", NODE, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)])
        self.assertEqual(host.calls[-1], ("close", 7))
        self.assertIn(("smi", UUID), host.calls)
        self.assertEqual(result["evidence"]["nvidia_smi"]["driver_version"], "570.1")
        self.assertEqual(result["evidence"]["render_node"]["open"], "ok")

    def test_allocation_gates_stop_before_cuda(self):
        for key, value in [("SLURM_JOB_GPUS", None), ("SLURM_JOB_GPUS", "0,1"),
                           ("SLURM_JOB_GPUS", "1\n"), ("CUDA_VISIBLE_DEVICES", None),
                           ("CUDA_VISIBLE_DEVICES", ""), ("CUDA_VISIBLE_DEVICES", "0,1"),
                           ("CUDA_VISIBLE_DEVICES", "-1"), ("CUDA_VISIBLE_DEVICES", "all")]:
            with self.subTest(key=key, value=value):
                host = FakeHost()
                if value is None:
                    del host.environ[key]
                else:
                    host.environ[key] = value
                self.run_host(host, "inconclusive", "allocation-gate")
                self.assertEqual(host.calls, [])

    def test_identity_failures_never_touch_device_nodes(self):
        other = "GPU-ffffffff-89ab-cdef-0123-456789abcdef"
        cases = {
            "cuda-unavailable": dict(identity=OSError("libcuda /users/x")),
            "cuda-error": dict(identity=device.CudaError(3)),
            "cuda-device-count": dict(identity=(2, None, None)),
            "cuda-bus-id-invalid": dict(identity=(1, UUID, "3b:00.0")),
            "visibility-uuid-mismatch": dict(environ={"SLURM_JOB_GPUS": "1",
                                                      "CUDA_VISIBLE_DEVICES": other}),
            "nvidia-smi-failed": dict(smi_row=subprocess.CalledProcessError(6, "x")),
            "nvidia-smi-unavailable": dict(smi_row=oserr(errno.ENOENT)),
            "nvidia-smi-unparsed": dict(smi_row=SMI_ROW * 2),
            "nvidia-smi-uuid-mismatch": dict(smi_row=SMI_ROW.replace(UUID, other)),
            "nvidia-smi-bus-id-mismatch": dict(smi_row=SMI_ROW.replace("3B", "3C")),
            "mig-not-disabled": dict(smi_row=SMI_ROW.replace("Disabled", "[N/A]")),
        }
        for reason, overrides in cases.items():
            with self.subTest(reason):
                host = FakeHost()
                vars(host).update(overrides)
                self.run_host(host, "inconclusive", reason)
                self.assertEqual([c for c in host.calls if c[0] in ("open", "lstat")], [])

    def test_matching_full_uuid_token_passes(self):
        host = FakeHost()
        host.environ["CUDA_VISIBLE_DEVICES"] = UUID
        result = self.run_host(host, "pass", "assigned-render-node-opened")
        self.assertIs(result["evidence"]["cuda"]["visibility_token_match"], True)

    def test_pci_identity_must_be_inspectable_nvidia_directory(self):
        for table, key, value, reason in [
                ("stats", PCI, oserr(errno.ENOENT), "pci-sysfs-uninspectable"),
                ("stats", PCI, SimpleNamespace(st_mode=stat.S_IFREG), "pci-sysfs-not-directory"),
                ("files", PCI + "/vendor", oserr(errno.EACCES), "pci-sysfs-uninspectable"),
                ("files", PCI + "/vendor", "0x1002\n", "pci-vendor-not-nvidia")]:
            with self.subTest(reason=reason, value=value):
                host = FakeHost()
                getattr(host, table)[key] = value
                self.run_host(host, "inconclusive", reason)
                self.assertEqual(opens(host), [])

    def no_render(self, drm_listing):
        host = FakeHost()
        host.dirs[PCI + "/drm"] = drm_listing
        host.dirs["/sys/class/drm"] = ["card0", "renderD128", "version"]
        host.links["/sys/class/drm/renderD128/device"] = "../../../0000:01:00.0"
        return host

    def test_missing_needs_two_consistent_sysfs_views(self):
        for listing in (["card1"], oserr(errno.ENOENT)):
            with self.subTest(listing=listing):
                host = self.no_render(listing)
                self.run_host(host, "missing", "no-render-node-for-device")
                self.assertEqual([c for c in host.calls if c[0] in ("open", "lstat")], [])

    def test_absent_drm_class_is_missing(self):
        host = self.no_render(oserr(errno.ENOENT))
        del host.dirs["/sys/class/drm"]
        host.dirs["/sys/class"] = ["pci_bus"]
        self.run_host(host, "missing", "no-render-node-for-device")

    def test_inspection_errors_are_not_absence(self):
        unreadable_listing = self.no_render(oserr(errno.EACCES))
        unreadable_class = self.no_render([])
        unreadable_class.dirs["/sys/class/drm"] = oserr(errno.EPERM)
        unreadable_link = self.no_render([])
        unreadable_link.links["/sys/class/drm/renderD128/device"] = oserr(errno.EACCES)
        hidden_class = self.no_render([])
        del hidden_class.dirs["/sys/class/drm"]
        for host in (unreadable_listing, unreadable_class, unreadable_link, hidden_class):
            self.run_host(host, "inconclusive", "drm-sysfs-uninspectable", True)
            self.assertEqual(opens(host), [])

    def test_class_view_owning_a_node_contradicts_absence(self):
        host = self.no_render([])
        host.links["/sys/class/drm/renderD128/device"] = "../../../" + BDF
        self.run_host(host, "inconclusive", "drm-sysfs-inconsistent", True)
        self.assertEqual(opens(host), [])

    def test_two_render_nodes_are_ambiguous(self):
        host = FakeHost()
        host.dirs[PCI + "/drm"] = ["renderD128", "renderD129"]
        self.run_host(host, "inconclusive", "render-node-ambiguous", True)
        self.assertEqual(opens(host), [])

    def test_node_is_not_opened_unless_it_matches_sysfs(self):
        for table, key, value, status, reason in [
                ("lstats", NODE, oserr(errno.ENOENT), "missing", "render-node-absent-in-dev"),
                ("lstats", NODE, oserr(errno.EACCES), "denied", "render-node-access-denied"),
                ("lstats", NODE, oserr(errno.EIO), "inconclusive", "render-node-uninspectable"),
                ("lstats", NODE, char(mode=stat.S_IFLNK), "inconclusive", "render-node-mismatch"),
                ("lstats", NODE, char(minor=128), "inconclusive", "render-node-mismatch"),
                ("files", PCI + "/drm/renderD129/dev", "junk\n", "inconclusive",
                 "drm-sysfs-uninspectable"),
                ("files", PCI + "/drm/renderD129/dev", oserr(errno.EACCES), "inconclusive",
                 "drm-sysfs-uninspectable")]:
            with self.subTest(reason=reason, value=value):
                host = FakeHost()
                getattr(host, table)[key] = value
                self.run_host(host, status, reason, True)
                self.assertEqual(opens(host), [])

    def test_open_errors(self):
        for code, status, reason in [
                (errno.EACCES, "denied", "render-node-access-denied"),
                (errno.EPERM, "denied", "render-node-access-denied"),
                (errno.ENXIO, "inconclusive", "render-node-open-failed")]:
            with self.subTest(code=code):
                host = FakeHost()
                host.opened = oserr(code)
                result = self.run_host(host, status, reason, True)
                self.assertEqual(result["evidence"]["render_node"]["open"], errno.errorcode[code])

    def test_swapped_node_fails_fstat_and_is_closed(self):
        for value, reason in [(char(minor=128), "render-node-mismatch"),
                              (oserr(errno.EIO), "render-node-uninspectable")]:
            host = FakeHost()
            host.fstats = value
            self.run_host(host, "inconclusive", reason, True)
            self.assertEqual(host.calls[-1], ("close", 7))

    def test_unexpected_error_reports_type_only(self):
        host = FakeHost()
        host.identity = RuntimeError("private detail /users/somebody")
        result = self.run_host(host, "inconclusive", "internal-error")
        self.assertEqual(result["evidence"]["error_type"], "RuntimeError")


class CudaIdentityTest(unittest.TestCase):
    def library(self, count=1, fail=None):
        def call(name, fill=lambda *a: None):
            def function(*args):
                if name == fail:
                    return 100
                fill(*args)
                return 0
            return function

        def set_count(ref):
            ref._obj.value = count

        def set_uuid(raw, dev):
            raw[:] = uuid.UUID(UUID[4:]).bytes

        def set_bus(buf, size, dev):
            buf.value = b"0000:3B:00.0"

        return SimpleNamespace(
            cuInit=call("cuInit"), cuDeviceGetCount=call("cuDeviceGetCount", set_count),
            cuDeviceGet=call("cuDeviceGet"),
            cuDeviceGetUuid_v2=call("cuDeviceGetUuid_v2", set_uuid),
            cuDeviceGetPCIBusId=call("cuDeviceGetPCIBusId", set_bus))

    def test_identity_from_driver_api(self):
        host = device.Host(load=lambda name: self.library())
        self.assertEqual(host.cuda_identity(), (1, UUID, "0000:3B:00.0"))

    def test_multiple_devices_are_not_queried(self):
        host = device.Host(load=lambda name: self.library(count=2, fail="cuDeviceGet"))
        self.assertEqual(host.cuda_identity(), (2, None, None))

    def test_driver_failure_raises(self):
        for name in ("cuInit", "cuDeviceGetUuid_v2", "cuDeviceGetPCIBusId"):
            with self.subTest(name), self.assertRaises(device.CudaError):
                device.Host(load=lambda _: self.library(fail=name)).cuda_identity()


if __name__ == "__main__":
    unittest.main()
