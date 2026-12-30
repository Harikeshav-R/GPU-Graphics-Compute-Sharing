"""Tests for libraries.py on a fabricated filesystem root with fake rpm/ldd."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import libraries

LIB = "usr/lib64"
MANIFEST = "usr/share/glvnd/egl_vendor.d/50_mesa.json"


def fake_run(ldd_out="\tlibc.so.6 => /usr/lib64/libc.so.6 (0x1)\n", ldd_rc=0, rpm_rc=0, fail=None):
    def run(argv):
        tool = os.path.basename(argv[0])
        if tool == fail:
            raise subprocess.TimeoutExpired(argv, 1)
        if tool == "rpm":
            return subprocess.CompletedProcess(argv, rpm_rc, "mesa 24.2.8-1.el9 x86_64\n", "")
        out = ldd_out.replace("/usr/", run.root + "/usr/")
        return subprocess.CompletedProcess(argv, ldd_rc, out, "")
    return run


class LibrariesTest(unittest.TestCase):
    def setUp(self):
        environment = mock.patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(os.path.realpath(tmp.name))
        for name in ("libEGL_mesa.so.0", "libEGL.so.1", "libOpenGL.so.0",
                     "libvulkan.so.1", "libc.so.6", "dri/libdril_dri.so"):
            self.write(f"{LIB}/{name}", "elf")
        os.symlink("libdril_dri.so", self.root / LIB / "dri/zink_dri.so")
        self.write(MANIFEST, json.dumps({"ICD": {"library_path": "libEGL_mesa.so.0"}}))

    def write(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def discover(self, **kwargs):
        run = fake_run(**kwargs)
        run.root = str(self.root)
        result = libraries.discover(root=str(self.root), run=run)
        return dict(result, **result["evidence"])

    def test_complete_install_passes_and_records_symlink(self):
        result = self.discover()
        self.assertEqual(result["status"], "pass", result["reason"])
        zink = result["components"]["zink_dri"]
        self.assertEqual(zink["links"], [["/usr/lib64/dri/zink_dri.so", "libdril_dri.so"]])
        self.assertEqual(zink["realpath"], "/usr/lib64/dri/libdril_dri.so")
        self.assertEqual(zink["package"], "mesa 24.2.8-1.el9 x86_64")
        self.assertNotIn(str(self.root), json.dumps(result))

    def test_absent_zink_is_missing(self):
        (self.root / LIB / "dri/zink_dri.so").unlink()
        result = self.discover()
        self.assertEqual(result["status"], "missing")
        self.assertIn("zink_dri", result["reason"])

    def test_broken_zink_link_is_missing(self):
        (self.root / LIB / "dri/libdril_dri.so").unlink()
        result = self.discover()
        self.assertEqual(result["components"]["zink_dri"]["status"], "missing")
        self.assertEqual(result["status"], "missing")

    def test_absent_mesa_manifest_is_missing_despite_other_vendor(self):
        (self.root / MANIFEST).unlink()
        self.write("usr/share/glvnd/egl_vendor.d/10_nvidia.json",
                   json.dumps({"ICD": {"library_path": "libEGL_nvidia.so.0"}}))
        result = self.discover()
        self.assertEqual(result["status"], "missing")
        self.assertEqual(result["components"]["egl_manifest"]["status"], "missing")

    def test_malformed_manifest_is_inconclusive_not_missing(self):
        self.write(MANIFEST, "{")
        self.assertEqual(self.discover()["status"], "inconclusive")

    def test_unresolved_dependency_is_missing(self):
        result = self.discover(ldd_out="\tlibgallium-24.2.8.so => not found\n")
        self.assertEqual(result["status"], "missing")
        self.assertIn("libgallium-24.2.8.so", result["reason"])

    def test_symbol_version_mismatch_is_missing(self):
        result = self.discover(ldd_out="/x: /usr/lib64/libc.so.6: version `GLIBC_2.99' not found (required by /x)\n")
        self.assertEqual(result["status"], "missing")

    def test_dependency_outside_system_dirs_is_inconclusive_and_redacted(self):
        result = self.discover(ldd_out="\tlibLLVM.so => /users/alice/lib/libLLVM.so (0x1)\n")
        self.assertEqual(result["status"], "inconclusive")
        self.assertNotIn("alice", json.dumps(result))

    def test_link_escaping_system_dirs_is_inconclusive_and_not_executed(self):
        self.write("home/alice/zink.so", "elf")
        link = self.root / LIB / "dri/zink_dri.so"
        link.unlink()
        os.symlink("../../../home/alice/zink.so", link)
        result = self.discover()
        zink = result["components"]["zink_dri"]
        self.assertEqual(zink["status"], "inconclusive")
        self.assertNotIn("dependencies", zink)
        self.assertNotIn("alice", json.dumps(result))

    def test_writable_library_is_inconclusive(self):
        os.chmod(self.root / LIB / "libvulkan.so.1", 0o777)
        self.assertEqual(self.discover()["components"]["vulkan_loader"]["status"], "inconclusive")

    def test_child_tools_get_no_loader_variables(self):
        os.environ.update(LD_PRELOAD="/x.so", LD_LIBRARY_PATH="/x", LD_AUDIT="/y.so",
                          PATH="/users/alice/bin")
        lines = libraries._run(["/usr/bin/env"]).stdout.splitlines()
        self.assertEqual(sorted(lines), ["LC_ALL=C", "PATH=/usr/bin:/bin"])

    def test_loader_override_is_inconclusive_even_if_defaults_look_complete_or_absent(self):
        for name in ("LD_PRELOAD", "LD_AUDIT", "__EGL_VENDOR_LIBRARY_DIRS",
                     "__EGL_VENDOR_LIBRARY_FILENAMES", "LIBGL_DRIVERS_PATH",
                     "MESA_LOADER_DRIVER_OVERRIDE", "VK_DRIVER_FILES"):
            with self.subTest(name), mock.patch.dict(os.environ, {name: "/users/alice/x"}):
                result = self.discover()
                self.assertEqual(result["status"], "inconclusive")
                self.assertIn(name, result["reason"])
                self.assertNotIn("alice", json.dumps(result))
        (self.root / LIB / "dri/zink_dri.so").unlink()
        os.environ["LIBGL_DRIVERS_PATH"] = "/x"
        self.assertEqual(self.discover()["status"], "inconclusive")

    def test_library_path_matters_only_when_it_shadows_an_inventoried_library(self):
        self.write("apps/cuda/lib/libcuda.so.1", "elf")
        os.environ["LD_LIBRARY_PATH"] = "/apps/cuda/lib:/usr/lib64"
        self.assertEqual(self.discover()["status"], "pass")
        for name in ("libvulkan.so.1", "libc.so.6"):
            with self.subTest(name):
                self.write("apps/cuda/lib/" + name, "elf")
                result = self.discover()
                self.assertEqual(result["status"], "inconclusive")
                self.assertIn(name, result["reason"])
                (self.root / "apps/cuda/lib" / name).unlink()

    def test_relative_and_empty_library_path_entries_resolve_against_cwd(self):
        self.write("work/libvulkan.so.1", "elf")
        self.write("work/rel/libEGL.so.1", "elf")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root / "work")
        for value, name in (("/usr/lib64:", "libvulkan.so.1"), (":/usr/lib64", "libvulkan.so.1"),
                            (".", "libvulkan.so.1"), ("rel", "libEGL.so.1")):
            with self.subTest(value):
                os.environ["LD_LIBRARY_PATH"] = value
                result = self.discover()
                self.assertEqual(result["status"], "inconclusive")
                self.assertEqual(result["shadowed_by_library_path"], [name])
        os.environ["LD_LIBRARY_PATH"] = ""  # ld.so ignores an empty variable
        self.assertEqual(self.discover()["status"], "pass")

    def test_tool_failures_are_inconclusive(self):
        for kwargs in ({"ldd_rc": 1}, {"rpm_rc": 1}, {"fail": "ldd"}, {"fail": "rpm"}):
            with self.subTest(**kwargs):
                self.assertEqual(self.discover(**kwargs)["status"], "inconclusive")

    @unittest.skipIf(os.geteuid() == 0, "root ignores directory modes")
    def test_uninspectable_directory_is_inconclusive_not_missing(self):
        dri = self.root / LIB / "dri"
        os.chmod(dri, 0)
        self.addCleanup(os.chmod, dri, 0o755)
        self.assertEqual(self.discover()["components"]["zink_dri"]["status"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
