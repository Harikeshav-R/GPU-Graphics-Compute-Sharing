#!/bin/sh
# Compile the patched private Zink driver inside the toolchain container.
# Compile only: nothing here creates an EGL display or a Vulkan instance.
#
# Usage, with this directory as the (read-only) working directory:
#   sh build.sh /abs/mesa-24.2.8.tar.xz /abs/output-dir
# The output directory is empty, or holds an earlier build to amend: then only
# files that differ from a clean patched extraction are replaced and rebuilt.
set -eu

sha256=999d0a854f43864fc098266aaf25600ce7961318a1e2e358bff94a7f53580e30

die() { echo "build.sh: $*" >&2; exit 1; }

[ $# -eq 2 ] || die "usage: build.sh /abs/mesa-24.2.8.tar.xz /abs/output-dir"
tarball=$1
out=$2
case $tarball in /*) ;; *) die "tarball path is not absolute" ;; esac
case $out in /*) ;; *) die "output path is not absolute" ;; esac
[ -f "$tarball" ] || die "no such tarball"
[ -d "$out" ] || die "no such output directory"
[ -z "$(ls -A "$out")" ] || [ -f "$out/build/build.ninja" ] || die "output directory is neither empty nor an earlier build"
here=$(pwd)
[ -f "$here/mesa.patch" ] && [ -f "$here/e16_gate.h" ] || die "run from the directory holding mesa.patch and e16_gate.h"

echo "$sha256  $tarball" | sha256sum -c - >/dev/null || die "tarball SHA-256 mismatch"

mkdir -p "$out/home" "$out/tmp"
export HOME="$out/home" TMPDIR="$out/tmp" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C.UTF-8

# Snapshot the inputs so the printed hashes are those of what gets compiled.
rm -rf "$out/inputs" "$out/clean"
mkdir "$out/inputs" "$out/clean"
cp "$here/mesa.patch" "$here/e16_gate.h" "$out/inputs/"
(cd "$out/inputs" && sha256sum mesa.patch e16_gate.h)

tar -xf "$tarball" -C "$out/clean"
clean=$out/clean/mesa-24.2.8
patch -d "$clean" -p1 --fuzz=0 --forward --batch --no-backup-if-mismatch < "$out/inputs/mesa.patch"
cp "$out/inputs/e16_gate.h" "$clean/src/gallium/drivers/zink/e16_gate.h"

src=$out/mesa-24.2.8
if [ -d "$src" ]; then
  # cp leaves a fresh mtime on each replaced file, so ninja rebuilds from it.
  python3 - "$clean" "$src" <<'EOF'
import filecmp, os, shutil, sys
clean, src = sys.argv[1:]
def files(root):
    return {os.path.relpath(os.path.join(top, n), root)
            for top, dirs, names in os.walk(root)
            for n in names + [d for d in dirs if os.path.islink(os.path.join(top, d))]}
new, old = files(clean), files(src)
for name in sorted(old - new):
    os.remove(os.path.join(src, name))
    print("removed", name)
for name in sorted(new):
    a, b = os.path.join(clean, name), os.path.join(src, name)
    if os.path.islink(a):
        continue
    if name not in old or not filecmp.cmp(a, b, shallow=False):
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copyfile(a, b)
        print("updated", name)
EOF
  diff -r --no-dereference "$clean" "$src" || die "source tree differs from a clean patched extraction"
else
  mv "$clean" "$src"
fi
rm -rf "$out/clean"

# surfaceless is added by meson whenever EGL is enabled; zink is the only driver.
[ -f "$out/build/build.ninja" ] || meson setup "$out/build" "$src" \
  --wrap-mode=nodownload --prefix="$out/install" --libdir=lib --buildtype=debugoptimized \
  -Dplatforms= -Degl-native-platform=surfaceless -Degl=enabled -Dglvnd=enabled \
  -Dopengl=true -Dgles1=disabled -Dgles2=disabled -Dshared-glapi=enabled \
  "-Dc_link_args=['-Wl,--disable-new-dtags,-rpath,\$ORIGIN']" \
  "-Dcpp_link_args=['-Wl,--disable-new-dtags,-rpath,\$ORIGIN']" \
  -Dglx=disabled -Dgbm=disabled -Dgallium-drivers=zink -Dvulkan-drivers= -Dvulkan-layers= \
  -Dllvm=disabled -Dgallium-va=disabled -Dgallium-vdpau=disabled -Dgallium-xa=disabled \
  -Dgallium-nine=false -Dosmesa=false -Dvideo-codecs= -Dzstd=disabled \
  -Dvalgrind=disabled -Dlibunwind=disabled -Dlmsensors=disabled -Dbuild-tests=false

meson compile -C "$out/build" -j 2
meson install -C "$out/build" --no-rebuild

# GLVND resolves a library_path containing a slash against the JSON's directory,
# so the private vendor file can only name the private library.
json=$out/install/share/glvnd/egl_vendor.d/50_mesa.json
sed -i 's|"libEGL_mesa\.so\.0"|"../../../lib/libEGL_mesa.so.0"|' "$json"

# Proof, without loading anything: required objects were compiled, Zink is the
# only Gallium driver, only the three expected libraries were installed (no
# alternate renderer), and they resolve to each other. The driver is linked into
# libgallium (no *_dri.so): libEGL_mesa calls dri_loader_get_extensions there.
python3 - "$out" <<'EOF'
import json, os, re, subprocess, sys
out = sys.argv[1]
build = out + "/build"
with open(build + "/compile_commands.json") as f:
    commands = json.load(f)
for name in ("egl/main/eglapi.c",
             "egl/drivers/dri2/platform_device.c", "egl/drivers/dri2/egl_dri2.c",
             "loader/loader.c", "gallium/auxiliary/pipe-loader/pipe_loader_drm.c",
             "gallium/frontends/dri/kopper.c", "gallium/drivers/zink/zink_screen.c"):
    found = [c for c in commands if c["file"].endswith("/src/" + name)
             # targets outside the default build leave no object
             and os.path.exists(os.path.join(c["directory"], c["output"]))]
    if not found:
        sys.exit("proof: not compiled: " + name)
    for c in found:
        if "-DHAVE_LIBDRM" not in c["command"] or "-DHAVE_ZINK" not in c["command"]:
            sys.exit("proof: built without libdrm or Zink: " + name)
        if not os.path.getsize(os.path.join(c["directory"], c["output"])):
            sys.exit("proof: empty object: " + c["output"])
        print("object", c["output"])
        if name.endswith("zink_screen.c"):
            deps = subprocess.run(["ninja", "-C", build, "-t", "deps", c["output"]],
                                  check=True, capture_output=True, text=True).stdout
            if "e16_gate.h" not in deps:
                sys.exit("proof: zink_screen.c compiled without e16_gate.h")
drivers = sorted({m[1] for c in commands
                  if (m := re.search(r"/gallium/drivers/([^/]+)/", c["file"]))})
if drivers != ["zink"]:
    sys.exit("proof: Gallium drivers built: %s" % drivers)
libraries = []
for top, _, files in os.walk(out + "/install"):
    for name in files:
        path = os.path.join(top, name)
        print("installed", os.path.relpath(path, out))
        if ".so" in name and not os.path.islink(path):
            libraries.append(name)
expected = ["libEGL_mesa.so", "libgallium-24.2.8.so", "libglapi.so"]
if sorted(re.sub(r"(\.so)\..*", r"\1", n) for n in libraries) != expected:
    sys.exit("proof: unexpected libraries: %s" % sorted(libraries))

lib = out + "/install/lib/"
def run(*argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True).stdout
for name, needed in (("libEGL_mesa.so.0", ["libgallium-24.2.8.so", "libglapi.so.0"]),
                     ("libgallium-24.2.8.so", ["libglapi.so.0"]),
                     ("libglapi.so.0", [])):
    dynamic = run("readelf", "-dW", lib + name)
    rpath = re.findall(r"\((RPATH|RUNPATH)\).*\[(.*)\]", dynamic)
    if rpath != [("RPATH", "$ORIGIN")]:
        sys.exit("proof: %s search path: %s" % (name, rpath))
    linked = re.findall(r"\(NEEDED\).*\[(.*)\]", dynamic)
    if not set(needed) <= set(linked):
        sys.exit("proof: %s does not need %s" % (name, needed))
    print("needed", name, *linked)

def symbols(name, which):
    return {line.split()[-1].split("@")[0]
            for line in run("nm", "-D", which, lib + name).splitlines()}
entry = "dri_loader_get_extensions"
if entry not in symbols("libEGL_mesa.so.0", "--undefined-only"):
    sys.exit("proof: libEGL_mesa does not import " + entry)
if entry not in symbols("libgallium-24.2.8.so", "--defined-only"):
    sys.exit("proof: libgallium does not export " + entry)
if b"zink_dri" in open(lib + "libEGL_mesa.so.0", "rb").read():
    sys.exit("proof: libEGL_mesa refers to a separate zink_dri")

vendor = out + "/install/share/glvnd/egl_vendor.d/50_mesa.json"
with open(vendor) as f:
    path = json.load(f)["ICD"]["library_path"]
target = os.path.realpath(os.path.join(os.path.dirname(vendor), path))
if "/" not in path or target != os.path.realpath(lib + "libEGL_mesa.so.0"):
    sys.exit("proof: vendor file names " + path)

for name in ("libEGL_mesa.so.0", "libgallium-24.2.8.so", "libglapi.so.0"):
    print("sha256", run("sha256sum", lib + name).split()[0], name)
print("proof: ok")
EOF
