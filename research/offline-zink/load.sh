#!/bin/sh
# E17 load provenance and negative controls on the unmodified E16 libraries.
# Run inside the confined container, from the directory holding this script:
#   sh load.sh /abs/e16-install
# Output: "E17LOAD ..." lines; exit 0 only if every check passes.
set -eu

die() { echo "E17LOAD fatal: $*" >&2; exit 1; }

[ $# -eq 1 ] || die "usage: load.sh /abs/e16-install"
case $1 in /*) ;; *) die "install prefix is not absolute" ;; esac
prefix=$(realpath -e "$1") || die "no such install prefix"
case $prefix in *:*) die "colon in install prefix" ;; esac

[ ! -e /dev/dri ] || die "/dev/dri present"
for node in /dev/nvidia* /dev/dxg /dev/kfd; do
   [ ! -e "$node" ] || die "GPU node present: $node"
done
[ ! -e /etc/ld.so.preload ] || die "/etc/ld.so.preload present"
[ -z "${LD_PRELOAD-}${LD_AUDIT-}${LD_LIBRARY_PATH-}" ] || die "loader override in environment"

# The E16 libraries and vendor manifest, checked before any process loads them.
verify() {
   (cd "$prefix" && sha256sum -c - <<'EOF'
b0ecba992fbb32436c60e2a5fca65dfe8e3df61d863f8aca4aff731d81b37bbf  lib/libEGL_mesa.so.0.0.0
ee6356c1eb2bfcf1e38995a7f819dd67495822e695ba82a46a410598d94f7b55  lib/libgallium-24.2.8.so
4b732020ecd0cb43d89cf832c505133a79d5749fb3f7e23a404a8d62e3ec58f8  lib/libglapi.so.0.0.0
fc4a5f67d4b79fe67823a760e3ba6d330dc3e423a026f75a93ccbce7e8adeb28  share/glvnd/egl_vendor.d/50_mesa.json
EOF
   ) >/dev/null
}
verify || die "E16 hash mismatch"
echo "E17LOAD e16-hashes=ok"

# recorded, not pinned: the system GLVND frontend
for lib in /usr/lib/*/libEGL.so.1 /usr/lib/*/libGLdispatch.so.0; do
   echo "E17LOAD frontend $(sha256sum "$(realpath -e "$lib")" | cut -d' ' -f1) ${lib##*/}"
done

work=$(mktemp -d /tmp/e17load.XXXXXX)
trap 'rm -rf "$work"' EXIT
gcc -std=c11 -Wall -Wextra -Werror -O1 -I. load_probe.c -o "$work/load_probe" -lEGL

manifest=$prefix/share/glvnd/egl_vendor.d/50_mesa.json
vendor=__EGL_VENDOR_LIBRARY_FILENAMES
failed=0

# run ID ARM [NAME=VALUE...]: one fresh process with only the named variables.
run() {
   id=$1 arm=$2
   shift 2
   status=0
   env -i "$@" timeout 20 "$work/load_probe" "$prefix" "$arm" >"$work/log" 2>&1 || status=$?
   sed "s|^|E17LOAD   $id: |" "$work/log"
   if [ "$status" -eq 0 ]; then
      echo "E17LOAD arm=$id result=pass"
   else
      echo "E17LOAD arm=$id result=FAIL exit=$status"
      failed=1
   fi
}

run default default "$vendor=$manifest"
run surfaceless surfaceless "$vendor=$manifest"
run software-default default "$vendor=$manifest" LIBGL_ALWAYS_SOFTWARE=1
run software-surfaceless surfaceless "$vendor=$manifest" LIBGL_ALWAYS_SOFTWARE=1
run zink-override surfaceless "$vendor=$manifest" MESA_LOADER_DRIVER_OVERRIDE=zink GALLIUM_DRIVER=zink
run no-devices devices "$vendor=$manifest"
run bad-device bad-device "$vendor=$manifest"
run missing-manifest no-vendor "$vendor=$work/absent.json"
run empty-manifest-list no-vendor "$vendor="
run system-substitution system-vendor

verify || die "E16 hash mismatch after the arms"
[ "$failed" -eq 0 ] || die "at least one arm failed"
echo "E17LOAD result=pass"
