"""Read-only inventory of installed Mesa EGL, Zink and loader libraries.

Nothing is dlopened and no device is opened or queried. Files are stat'ed, vendor
manifests are read, and trusted files are given to `rpm -qf` and `ldd` (which
traces the dynamic loader without running the library). Standard library only.

The inventory describes the default system paths. The child tools get a clean
environment, and an active environment that could load something else makes the
result inconclusive.
"""
import errno
import json
import os
import subprocess

LIB_DIR = "/usr/lib64"
EGL_DIRS = ("/etc/glvnd/egl_vendor.d", "/usr/share/glvnd/egl_vendor.d")
ICD_DIRS = ("/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d")
TRUSTED = (LIB_DIR, "/usr/share", "/etc")
LIBRARIES = {  # component -> path relative to LIB_DIR
    "zink_dri": "dri/zink_dri.so",
    "egl_loader": "libEGL.so.1",
    "gl_loader": "libOpenGL.so.0",
    "vulkan_loader": "libvulkan.so.1",  # Zink dlopens it, so ldd never lists it
}
# Any of these can select something other than the inventoried defaults. Names
# only are reported: values can carry user paths. LD_LIBRARY_PATH is routinely
# set by modules, so it is judged by what it actually shadows.
OVERRIDES = (
    "LD_PRELOAD", "LD_AUDIT", "LIBGL_DRIVERS_PATH", "LIBGL_ALWAYS_SOFTWARE",
    "GBM_BACKENDS_PATH", "MESA_LOADER_DRIVER_OVERRIDE", "GALLIUM_DRIVER",
    "__EGL_VENDOR_LIBRARY_DIRS", "__EGL_VENDOR_LIBRARY_FILENAMES",
    "VK_ICD_FILENAMES", "VK_DRIVER_FILES",
)
LIMITS = (
    "Only the listed system paths were searched; module trees and private installs were not.",
    "Presence, ownership and link-time dependencies only: nothing was loaded, so Zink "
    "initialization, dlopened dependencies and hardware rendering are untested.",
    "vulkan_icds is informational and does not affect status.",
    "Components describe default system paths, not the active environment.",
)
UNTRUSTED = "<outside-trusted-paths>"


def _run(argv):
    return subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, timeout=10,
                          env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})


class _System:
    def __init__(self, root, run):
        self.root = os.path.realpath(root)
        self.owner = os.stat(self.root).st_uid  # uid 0 for the real root
        self.run = run

    def host(self, path):
        return os.path.join(self.root, path.lstrip("/"))

    def public(self, real):
        """Root-relative form of a resolved path, or None if outside TRUSTED."""
        relative = "/" + os.path.relpath(real, self.root)
        if any(relative.startswith(prefix + "/") for prefix in TRUSTED):
            return relative
        return None

    def inspect(self, path):
        """Resolve one file: status, symlink chain and trust, without reading it."""
        entry = {"status": "pass", "reason": "present", "path": path, "links": []}
        current, shown = self.host(path), path
        try:
            while os.path.islink(current) and len(entry["links"]) < 16:
                target = os.readlink(current)
                current = os.path.normpath(os.path.join(os.path.dirname(current), target))
                following = self.public(current) or UNTRUSTED
                entry["links"].append([shown, UNTRUSTED if following == UNTRUSTED else target])
                shown = following
            info = os.stat(self.host(path))
        except OSError as error:
            if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                return _set(entry, "missing", "broken symlink" if entry["links"] else "not found")
            return _set(entry, "inconclusive", "cannot inspect: " + errno.errorcode.get(error.errno, "OSError"))
        entry["realpath"] = self.public(os.path.realpath(self.host(path)))
        if entry["realpath"] is None:
            entry["realpath"] = UNTRUSTED
            return _set(entry, "inconclusive", "resolves outside trusted paths")
        if info.st_uid != self.owner or info.st_mode & 0o022:
            return _set(entry, "inconclusive", "not root-owned or is group/world writable")
        return entry

    def library(self, path):
        entry = self.inspect(path)
        if entry["status"] != "pass":
            return entry
        real = self.host(entry["realpath"])
        try:
            package = self.run(["/usr/bin/rpm", "-qf", "--qf",
                                "%{NAME} %{VERSION}-%{RELEASE} %{ARCH}\n", real])
            loader = self.run(["/usr/bin/ldd", real])
        except (OSError, subprocess.SubprocessError) as error:
            return _set(entry, "inconclusive", "tool failed: " + type(error).__name__)
        entry["package"] = package.stdout.strip() if package.returncode == 0 else None
        entry["dependencies"] = []
        unresolved, untrusted = [], False
        for line in (loader.stdout + loader.stderr).splitlines():
            line = line.strip()
            if "not found" in line:
                if "version `" in line:
                    unresolved.append(line[line.index("version `"):].split(" (required")[0])
                else:
                    name = line.split(" => ")[0]
                    unresolved.append(name)
                    entry["dependencies"].append({"name": name, "path": None})
            elif " => " in line:
                name, target = line.split(" => ", 1)
                shown = self.public(os.path.realpath(target.rsplit(" (", 1)[0]))
                untrusted = untrusted or shown is None
                entry["dependencies"].append({"name": name, "path": shown or UNTRUSTED})
        if unresolved:
            return _set(entry, "missing", "unresolved: " + ", ".join(unresolved))
        if loader.returncode != 0:
            return _set(entry, "inconclusive", "ldd exited %d" % loader.returncode)
        if untrusted:
            return _set(entry, "inconclusive", "dependency resolves outside trusted paths")
        if entry["package"] is None:
            return _set(entry, "inconclusive", "rpm could not attribute the file to a package")
        return entry

    def manifests(self, directories):
        found = []
        for directory in directories:
            try:
                names = sorted(os.listdir(self.host(directory)))
            except FileNotFoundError:
                continue
            except OSError:
                found.append({"path": directory, "status": "inconclusive",
                              "reason": "directory cannot be listed", "library_path": None})
                continue
            for name in names:
                if not name.endswith(".json"):
                    continue
                entry = self.inspect(directory + "/" + name)
                entry["library_path"] = None
                if entry["status"] == "pass":
                    try:
                        with open(self.host(entry["realpath"])) as stream:
                            library = json.load(stream)["ICD"]["library_path"]
                        if not isinstance(library, str) or not library:
                            raise ValueError
                        if os.path.isabs(library):
                            library = self.public(os.path.realpath(self.host(library))) or UNTRUSTED
                        entry["library_path"] = library
                    except (OSError, ValueError, KeyError, TypeError):
                        _set(entry, "inconclusive", "unreadable or malformed manifest")
                found.append(entry)
        return found


def _set(entry, status, reason):
    entry["status"], entry["reason"] = status, reason
    return entry


def _shadowed(system, components):
    """Inventoried library names that LD_LIBRARY_PATH would resolve elsewhere."""
    value = os.environ.get("LD_LIBRARY_PATH")
    if not value:
        return []
    names = set()
    for entry in components.values():
        if "path" in entry:
            names.add(os.path.basename(entry["path"]))
        names.update(dep["name"] for dep in entry.get("dependencies", ()))
    default = os.path.realpath(system.host(LIB_DIR))
    # ld.so reads an empty or relative entry against the working directory.
    directories = [system.host(part) if os.path.isabs(part) else os.path.abspath(part or ".")
                   for part in value.replace(";", ":").split(":")]
    return sorted(name for name in names
                  if any(os.path.realpath(directory) != default
                         and os.path.exists(os.path.join(directory, name))
                         for directory in directories))


def discover(root="/", run=_run):
    system = _System(root, run)
    manifests = system.manifests(EGL_DIRS)
    mesa = [m for m in manifests
            if os.path.basename(m["library_path"] or "").startswith("libEGL_mesa.so")]
    usable = [m for m in mesa if m["status"] == "pass"]
    if usable:
        manifest = {"status": "pass", "reason": "present", "path": usable[0]["path"]}
        library = usable[0]["library_path"]
    else:
        unknown = any(m["status"] == "inconclusive" for m in manifests)
        manifest = {"status": "inconclusive" if unknown else "missing",
                    "reason": "no usable Mesa EGL vendor manifest in searched directories"}
        library = "libEGL_mesa.so.0"
    components = {"egl_manifest": manifest,
                  "egl_mesa": system.library(os.path.join(LIB_DIR, library))}
    for name, relative in LIBRARIES.items():
        components[name] = system.library(LIB_DIR + "/" + relative)

    status, reason = "pass", "all required components present in searched system paths"
    for wanted in ("missing", "inconclusive"):
        failed = ["%s: %s" % (name, entry["reason"])
                  for name, entry in components.items() if entry["status"] == wanted]
        if failed:
            status, reason = wanted, "; ".join(failed)
            break
    overrides = [name for name in OVERRIDES if name in os.environ]
    shadowed = _shadowed(system, components)
    if overrides or shadowed:
        status = "inconclusive"
        reason = "active environment differs from default paths: " + ", ".join(
            overrides + ["LD_LIBRARY_PATH shadows " + name for name in shadowed])
    evidence = {
        "components": components,
        "egl_manifests": manifests,
        "vulkan_icds": system.manifests(ICD_DIRS),
        "environment_set": overrides + (["LD_LIBRARY_PATH"] if "LD_LIBRARY_PATH" in os.environ else []),
        "shadowed_by_library_path": shadowed,
        "searched": [LIB_DIR] + list(EGL_DIRS) + list(ICD_DIRS),
        "limits": list(LIMITS),
    }
    return {"status": status, "reason": reason, "evidence": evidence}
