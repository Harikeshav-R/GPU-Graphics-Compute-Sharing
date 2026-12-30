#!/bin/sh
# Compile the E17 test program into /tmp and run every case in a fresh process
# with an empty environment. Exits nonzero unless every case passes.
#
# Usage: sh cases.sh /abs/install-prefix   (holding lib/libe17synth.so)
set -eu

die() { echo "cases.sh: $*" >&2; exit 1; }

[ $# -eq 1 ] || die "usage: cases.sh /abs/install-prefix"
prefix=$1
here=$(cd "$(dirname "$0")" && pwd)
[ -f "$prefix/lib/libe17synth.so" ] || die "no $prefix/lib/libe17synth.so"
[ ! -e /dev/dri ] || die "/dev/dri exists"

bin=$(mktemp /tmp/e17_test.XXXXXX)
cc -std=c11 -Wall -Wextra -Werror -Wno-missing-field-initializers -O1 -g \
  -I"$here" "$here/e17_test.c" -o "$bin" \
  -L"$prefix/lib" -le17synth -Wl,-rpath,"$prefix/lib" -lEGL

total=0
failed=0
# Captured first: a failed --list must not leave a shorter run that passes.
names=$("$bin" --list) || die "--list failed"
for name in $names; do
  total=$((total + 1))
  status=0
  env -i HOME=/tmp LC_ALL=C.UTF-8 timeout 30 "$bin" "$name" "$prefix" || status=$?
  if [ "$status" -ne 0 ]; then
    failed=$((failed + 1))
    echo "{\"case\":\"$name\",\"exit\":$status}"
  fi
done
echo "{\"cases\":$total,\"failed\":$failed}"
[ "$total" -gt 0 ] && [ "$failed" -eq 0 ]
