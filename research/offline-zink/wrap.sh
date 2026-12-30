#!/bin/sh
# Turn a writable copy of the E16 patched tree into the E17 test copy: in four
# translation units only, X.c moves to X_prod.c (bytes unchanged) and a new X.c
# includes e17_seam.h before it.
#
# Usage: sh wrap.sh /abs/copy/mesa-24.2.8 /abs/record [/abs/e16/mesa-24.2.8]
# The record gets one "sha256 path" line per production source. With the third
# argument each source must also be byte-identical to that tree's.
set -eu

die() { echo "wrap.sh: $*" >&2; exit 1; }

[ $# -ge 2 ] || die "usage: wrap.sh tree record [pristine-tree]"
src=$1
record=$2
pristine=${3-}
here=$(cd "$(dirname "$0")" && pwd)
: > "$record"

wrap() {
  file=$src/$1
  prod=${file%.c}_prod.c
  [ -f "$file" ] || die "no such source: $1"
  [ ! -e "$prod" ] || die "already wrapped: $1"
  [ -z "$pristine" ] || cmp "$file" "$pristine/$1" || die "differs from E16: $1"
  before=$(sha256sum "$file" | cut -d' ' -f1)
  mv "$file" "$prod"
  cp "$here/e17_seam.h" "$here/e17_synth.h" "$(dirname "$file")/"
  printf '#define %s\n#include "e17_seam.h"\n#include "%s"\n' \
    "$2" "$(basename "$prod")" > "$file"
  [ "$(sha256sum "$prod" | cut -d' ' -f1)" = "$before" ] || die "changed: $1"
  echo "$before $1" >> "$record"
}

wrap src/egl/main/egldevice.c E17_TU_EGLDEVICE
wrap src/egl/drivers/dri2/platform_device.c E17_TU_PLATFORM_DEVICE
wrap src/loader/loader.c E17_TU_LOADER
wrap src/gallium/drivers/zink/zink_screen.c E17_TU_ZINK
