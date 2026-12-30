#!/bin/sh
# E17 synthetic stage, inside the confined container: wrap four translation
# units in a clone of the E16 output, build libe17synth, relink the two Mesa
# libraries against it, check the result without loading it, then run the cases.
# Expects /e16 (read-only), /work (read-only), /out (the clone) and /evidence.
set -eu

die() { echo "build-synthetic.sh: $*" >&2; exit 1; }

export HOME=/tmp TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 LC_ALL=C.UTF-8
build=/out/build
lib=/out/install/lib

sh /work/wrap.sh /out/mesa-24.2.8 /evidence/wrap.sha256 /e16/mesa-24.2.8

# libe17synth takes zink_screen.c's defines and include paths, but exports.
python3 - "$build" "$lib/libe17synth.so" <<'EOF'
import json, shlex, subprocess, sys
build, target = sys.argv[1:]
with open(build + "/compile_commands.json") as f:
    [command] = [c["command"] for c in json.load(f)
                 if c["file"].endswith("/gallium/drivers/zink/zink_screen.c")]
words = iter(shlex.split(command)[1:])
flags = []
for word in words:
    if word in ("-o", "-MF", "-MQ", "-MT", "-c"):
        next(words)
    elif word not in ("-MD", "-MMD"):
        flags.append(word)
subprocess.run(["cc", *flags, "-I/work", "-fvisibility=default", "-fPIC", "-shared",
                "/work/e17_drm.c", "/work/e17_vk.c", "-o", target,
                "-Wl,-soname,libe17synth.so", "-Wl,--no-undefined",
                "-Wl,--disable-new-dtags,-rpath,$ORIGIN", "-ldrm"],
               check=True, cwd=build)
EOF

meson configure "$build" "-Dcpp_link_args=['-Wl,--disable-new-dtags,-rpath,\$ORIGIN','-L$lib','-Wl,--no-as-needed','-le17synth','-Wl,--as-needed']"
meson compile -C "$build" -j 2
meson install -C "$build" --no-rebuild
sed -i 's|"libEGL_mesa\.so\.0"|"../../../lib/libEGL_mesa.so.0"|' /out/install/share/glvnd/egl_vendor.d/50_mesa.json

# The wrapped objects must not reach any boundary their seam renames.
python3 - "$build" <<'EOF'
import json, os, subprocess, sys
build = sys.argv[1]
device = {"drmGetDevice2", "drmFreeDevice"}
banned = {
    "egl/main/egldevice.c": device | {"drmGetDevices2"},
    "egl/drivers/dri2/platform_device.c":
        {"drmGetRenderDeviceNameFromFd", "drmGetPrimaryDeviceNameFromFd"},
    "loader/loader.c": device | {"open", "open64", "__open64_2", "fstat", "fstat64",
                                 "os_read_file", "drmGetVersion", "drmFreeVersion"},
    "gallium/drivers/zink/zink_screen.c":
        device | {"stat", "stat64", "fstat", "fstat64", "util_dl_open",
                  "util_dl_get_proc_address", "util_dl_close"},
}
with open(build + "/compile_commands.json") as f:
    commands = json.load(f)
bad = False
for name, names in banned.items():
    objects = [o for c in commands if c["file"].endswith("/src/" + name)
               and os.path.exists(o := os.path.join(c["directory"], c["output"]))]
    if not objects:
        sys.exit("audit: no object for " + name)
    for obj in objects:
        out = subprocess.run(["nm", "-u", obj], check=True, capture_output=True, text=True).stdout
        undefined = {line.split()[-1].split("@")[0] for line in out.splitlines()}
        seam = sorted(s for s in undefined if s.startswith("e17_"))
        leaked = sorted(undefined & names)
        print("audit", name, "seam=" + ",".join(seam), "leaked=" + ",".join(leaked))
        bad |= bool(leaked) or not seam
sys.exit("audit: failed" if bad else 0)
EOF

for name in libEGL_mesa.so.0 libgallium-24.2.8.so; do
  readelf -dW "$lib/$name" | grep -q 'NEEDED.*\[libe17synth\.so\]' || die "$name does not need libe17synth.so"
done
for name in libEGL_mesa.so.0 libgallium-24.2.8.so libglapi.so.0 libe17synth.so; do
  echo "needed $name $(readelf -dW "$lib/$name" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | tr '\n' ' ')"
done
nm -D --undefined-only "$lib/libe17synth.so" > /evidence/libe17synth.undefined
! grep -E ' vk[A-Z]' /evidence/libe17synth.undefined || die "libe17synth imports Vulkan"
(cd /out/install && sha256sum lib/libEGL_mesa.so.0 lib/libgallium-24.2.8.so lib/libglapi.so.0 \
  lib/libe17synth.so share/glvnd/egl_vendor.d/50_mesa.json) | tee /evidence/synthetic.sha256

status=0
sh /work/cases.sh /out/install > /evidence/cases.jsonl 2> /evidence/cases.stderr || status=$?
cat /evidence/cases.jsonl
cat /evidence/cases.stderr >&2
exit "$status"
