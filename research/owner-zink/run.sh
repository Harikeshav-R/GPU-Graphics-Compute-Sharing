#!/bin/sh
# E19 offline run, from the host:
#   sh run.sh /abs/e16-output /abs/mesa-24.2.8.tar.xz /abs/empty-workspace
# CPU only, in the E17 confinement: rebuild the patched Zink with the E18 and
# E19 deltas on a clone of the E16 output, then check that build. E16, E17 and
# E18 files are read, never changed; staged copies exist only in the workspace.
#   actual    E16 build.sh on the composed patch (the real E19 libraries)
#   load      E17 load controls on those libraries
#   baseline  unchanged E17 synthetic build and cases
#   e18       E18 cases; its fake gains the one entry point E19 preflights
#   e19       the same build with the E19 fake Vulkan and cases
#   unit      test_queue.c and test_cuda.c, sanitized and optimized
set -eu

image=sha256:93bf736d471358db9a5d80553506c13000880f0d2a7b134357482c70ecb9b470

die() { echo "run.sh: $*" >&2; exit 1; }

[ $# -eq 3 ] || die "usage: run.sh /abs/e16-output /abs/mesa.tar.xz /abs/empty-workspace"
e16_out=$1
tarball=$2
ws=$3
for path in "$e16_out" "$tarball" "$ws"; do
  case $path in *,*) die "comma in path" ;; /*) ;; *) die "path is not absolute" ;; esac
done
[ -d "$e16_out" ] && [ -f "$tarball" ] && [ -d "$ws" ] || die "missing input"
[ -z "$(ls -A "$ws")" ] || die "workspace is not empty"
here=$(cd "$(dirname "$0")" && pwd)
research=$(cd "$here/.." && pwd)
private=$research/private-zink
offline=$research/offline-zink
queue=$research/queue-zink
e16_out=$(cd "$e16_out" && pwd -P)
ws=$(cd "$ws" && pwd -P)
case $ws/ in "$e16_out"/*) die "workspace is inside the E16 output" ;; esac
[ "$(docker image inspect --format '{{.Id}}' "$image")" = "$image" ] || die "pinned image is missing"
export PYTHONDONTWRITEBYTECODE=1
for name in e19_cuda.h mesa-e19.patch test_cuda.c e19_vk.c e19_e18_vk.c e19_synth.h e19_seam_tail.h \
  e19_test.c verify.py mutate.py; do
  [ -f "$here/$name" ] || die "missing $name"
done

# Frozen inputs: the archive, and every E16, E17 and E18 source as E18 ran it.
echo "999d0a854f43864fc098266aaf25600ce7961318a1e2e358bff94a7f53580e30  $tarball" |
  shasum -a 256 -c - >/dev/null || die "tarball SHA-256 mismatch"
frozen=$queue/evidence/final/sources.sha256
echo "f8a1e3809592f697e90d08ec1cb2f9ba8d4cb828cf658363605e8c1c7f07bf6d  $frozen" |
  shasum -a 256 -c - >/dev/null || die "E18 source record changed"
(cd "$research" && shasum -a 256 -c "$frozen" >/dev/null) || die "E16, E17 or E18 sources changed"

# Reused from the pinned E17 and E18 runners: digests, the confined stage() and
# the closed-case-list checks.
eval "$(sed -n '/^digest() {/,/^}/p; /^tree_digests() {/,/^}/p; s/^stage() {/confined_stage() {/; /^confined_stage() {/,/^}/p' "$offline/run.sh")"
eval "$(sed -n '/^passed() {/p; /^require_cases() {/,/^}/p' "$queue/run.sh")"
# confined_stage() sets id to the container it creates and removes it itself; the
# trap covers an interrupted stage. id is set only while such a container may
# exist, never inherited, so nothing else is ever removed.
unset id
stage() {
  confined_stage "$@"
  unset id
}
trap '[ -z "${id-}" ] || docker rm --force "$id" >/dev/null 2>&1 || :' EXIT
trap 'exit 130' HUP INT TERM

evidence=$ws/evidence
mkdir "$evidence" "$evidence/baseline" "$evidence/e18" "$evidence/e19" \
  "$ws/actual" "$ws/synth-baseline" "$ws/synth-e18" "$ws/synth-e19" \
  "$ws/work-actual" "$ws/work-load" "$ws/work-e18" "$ws/work-e19" "$ws/work-unit"
echo "$image" > "$evidence/image.txt"
repo_status() { git -C "$here" status --porcelain; }
repo_status > "$evidence/git-before.txt"
source_digests() {
  (cd "$research" && find private-zink offline-zink queue-zink owner-zink \
    -path '*/evidence' -prune -o -type f -print |
    LC_ALL=C sort | while IFS= read -r file; do shasum -a 256 "$file"; done)
}
source_digests > "$evidence/sources.sha256"

# The E16 output must be the tree E17 ran on; so must the clone that is built.
pinned() { grep -E '  (install|mesa-24\.2\.8|inputs|build|build-used)$' "$1"; }
tree_digests "$e16_out" > "$evidence/e16-before.txt"
[ "$(pinned "$evidence/e16-before.txt")" = "$(pinned "$offline/evidence/final/e16-before.txt")" ] ||
  die "E16 output differs from the E17 record"
cp -Rpc "$e16_out/." "$ws/actual/"
tree_digests "$ws/actual" > "$evidence/clone.txt"
[ "$(pinned "$evidence/clone.txt")" = "$(pinned "$evidence/e16-before.txt")" ] || die "bad clone"

# --- actual: E16 patch, E18 delta and header, E19 delta and header.
cp "$private/build.sh" "$private/e16_gate.h" "$offline/preflight.sh" "$ws/work-actual/"
zink=src/gallium/drivers/zink
# new_file HEADER: append it to the delta as a file creation.
new_file() {
  status=0
  diff -u --label /dev/null --label "b/$zink/${1##*/}" /dev/null "$1" \
    >> "$evidence/delta.patch" || status=$?
  [ "$status" -eq 1 ] || die "could not express ${1##*/} as a patch"
}
cp "$queue/mesa-e18.patch" "$evidence/delta.patch"
new_file "$queue/e18_queue.h"
cat "$here/mesa-e19.patch" >> "$evidence/delta.patch"
new_file "$here/e19_cuda.h"
cat "$private/mesa.patch" "$evidence/delta.patch" > "$ws/work-actual/mesa.patch"

e16=$e16_out
work=$ws/work-actual
# Ninja must record both new headers for the zink_screen object itself, and the
# real libraries must neither need nor import anything from the test fakes.
stage actual 'sh /work/build.sh /in/mesa.tar.xz /out &&
  obj=$(ninja -C /out/build -t targets all | sed -n "s|^\([^:]*zink_screen\.c\.o\):.*|\1|p") &&
  [ -n "$obj" ] &&
  ninja -C /out/build -t deps "$obj" > /tmp/deps && cat /tmp/deps &&
  grep -q "(VALID)" /tmp/deps && grep -q "zink/e18_queue\.h" /tmp/deps &&
  grep -q "zink/e19_cuda\.h" /tmp/deps &&
  for lib in /out/install/lib/libEGL_mesa.so.0 /out/install/lib/libgallium-24.2.8.so; do
    readelf -dW "$lib" > /tmp/needed && nm -D --undefined-only "$lib" > /tmp/undefined &&
    ! grep -q libe17synth /tmp/needed && ! grep -q -E " e1[0-9]_" /tmp/undefined || exit 1
  done' \
  --mount "type=bind,src=$tarball,dst=/in/mesa.tar.xz,readonly" \
  --mount "type=bind,src=$ws/actual,dst=/out"
grep -qx 'actual exit=0' "$evidence/status.txt" || die "actual build failed; see actual.log"

# build.sh replaces exactly the files that differ from E16: the deltas' files.
[ "$(sed -n 's/^updated //p' "$evidence/actual.log" | LC_ALL=C sort)" = \
  "$(sed -n 's|^+++ b/\([^[:space:]]*\).*|\1|p' "$evidence/delta.patch" | LC_ALL=C sort -u)" ] ||
  die "rebuilt sources are not the deltas' files"
! grep -q -e '^removed ' -e 'warning:' "$evidence/actual.log" || die "removal or warning in actual.log"
# What ninja rebuilt: log entries the E16 build does not have.
LC_ALL=C sort "$e16_out/build/.ninja_log" > "$ws/ninja-e16.tmp"
LC_ALL=C sort "$ws/actual/build/.ninja_log" | LC_ALL=C comm -13 "$ws/ninja-e16.tmp" - \
  > "$evidence/actual-rebuilt.ninja_log"
grep -q 'zink_screen\.c\.o' "$evidence/actual-rebuilt.ninja_log" || die "zink_screen.c was not rebuilt"

tree_digests "$ws/actual" > "$evidence/actual-built.txt"
(cd "$ws/actual/install" && shasum -a 256 lib/libEGL_mesa.so.0.0.0 lib/libgallium-24.2.8.so \
  lib/libglapi.so.0.0.0 share/glvnd/egl_vendor.d/50_mesa.json) > "$evidence/actual.sha256"

# --- load: E17 load.sh, its four E16 hashes replaced by this candidate's.
cp "$offline/preflight.sh" "$offline/load.sh" "$offline/load_probe.c" "$offline/e17_maps.h" "$ws/work-load/"
while read -r hash file; do
  sed "s|^[0-9a-f]\{64\}  $file\$|$hash  $file|" "$ws/work-load/load.sh" > "$ws/load.tmp"
  mv "$ws/load.tmp" "$ws/work-load/load.sh"
  grep -qxF "$hash  $file" "$ws/work-load/load.sh" || die "no load.sh pin for $file"
done < "$evidence/actual.sha256"
sed 's/e16-hashes=ok/candidate-hashes=ok/; s/E16 hash mismatch/candidate hash mismatch/' \
  "$ws/work-load/load.sh" > "$ws/load.tmp"
mv "$ws/load.tmp" "$ws/work-load/load.sh"
grep -q 'candidate-hashes=ok' "$ws/work-load/load.sh" || die "load.sh not relabelled"
! grep -q -e 'e16-hashes' -e 'E16 hash mismatch' "$ws/work-load/load.sh" || die "load.sh not relabelled"

e16=$ws/actual
work=$ws/work-load
stage load 'sh /work/load.sh /e16/install'

# synthetic NAME WORKDIR: build-synthetic.sh on a fresh clone of the actual
# build (/e16 is that build, so wrap.sh compares the wrapped sources with it),
# then show that the clone's Mesa sources differ from it only by the wrapping.
synthetic() {
  cp -Rpc "$ws/actual/." "$ws/synth-$1/"
  work=$2
  stage "$1" 'sh /work/build-synthetic.sh' \
    --mount "type=bind,src=$ws/synth-$1,dst=/out" \
    --mount "type=bind,src=$evidence/$1,dst=/evidence"
  status=0
  (cd "$ws" && LC_ALL=C diff -rq actual/mesa-24.2.8 "synth-$1/mesa-24.2.8") \
    > "$evidence/$1/tree.diff" || status=$?
  [ "$status" -eq 1 ] || die "$1: could not compare the synthetic sources"
  [ "$(sed -n 's|^Files actual/mesa-24.2.8/\(.*\) and .* differ$|changed \1|p
      s|^Only in synth-[a-z0-9]*/mesa-24.2.8/\(.*\): \(.*\)$|added \1/\2|p
      t
      s|^|unexpected |p' "$evidence/$1/tree.diff" | LC_ALL=C sort)" = \
    "$(for source in egl/main/egldevice egl/drivers/dri2/platform_device loader/loader \
         gallium/drivers/zink/zink_screen; do
         dir=src/${source%/*}
         printf '%s\n' "changed src/$source.c" "added src/${source}_prod.c" \
           "added $dir/e17_seam.h" "added $dir/e17_synth.h"
       done | LC_ALL=C sort)" ] ||
    die "$1: synthetic sources differ by more than the wrapping"
}

# --- baseline: E17's synthetic stage exactly as it is, on the E19 sources.
synthetic baseline "$offline"

# --- e18 and e19: the same scripts, fakes and test programs under the names
# build-synthetic.sh and cases.sh compile; originals are staged as *_base.c.
# E17's and E18's fakes are staged unchanged; the appended seam tail sends Zink's
# loader lookups to a wrapper in front of them.
for work in "$ws/work-e18" "$ws/work-e19"; do
  for name in preflight.sh build-synthetic.sh wrap.sh cases.sh e17_synth.h e17_maps.h e17_drm.c; do
    cp "$offline/$name" "$work/"
  done
  cat "$offline/e17_seam.h" "$here/e19_seam_tail.h" > "$work/e17_seam.h"
  cp "$queue/e18_synth.h" "$queue/e18_queue.h" "$here/e19_cuda.h" "$here/e19_synth.h" "$work/"
  cp "$offline/e17_vk.c" "$work/e17_vk_base.c"
  cp "$offline/e17_test.c" "$work/e17_test_base.c"
  cp "$queue/e18_vk.c" "$work/e18_vk_layer.c"
done
status=0
diff -u --label offline-zink/e17_seam.h --label staged/e17_seam.h \
  "$offline/e17_seam.h" "$ws/work-e18/e17_seam.h" > "$evidence/seam.diff" || status=$?
[ "$status" -eq 1 ] || die "staged seam not recorded"
# The E18 cases keep their test program; their fake also offers the instance
# vkDestroyDevice that E19 requires before an opted-in creation.
cp "$here/e19_e18_vk.c" "$ws/work-e18/e17_vk.c"
cp "$queue/e18_test.c" "$ws/work-e18/e17_test.c"
synthetic e18 "$ws/work-e18"
cp "$here/e19_vk.c" "$ws/work-e19/e17_vk.c"
cp "$here/e19_test.c" "$ws/work-e19/e17_test.c"
synthetic e19 "$ws/work-e19"

# --- unit: fake dispatch only, against the pinned E16 Vulkan headers.
cp "$offline/preflight.sh" "$queue/e18_queue.h" "$queue/test_queue.c" \
  "$here/e19_cuda.h" "$here/test_cuda.c" "$ws/work-unit/"
work=$ws/work-unit
stage unit 'cd /tmp &&
  flags="-std=c11 -Wall -Wextra -Werror -pedantic -I/e16/mesa-24.2.8/include" &&
  for t in test_queue test_cuda; do
    cc $flags -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all /work/$t.c -o $t.san &&
    cc $flags -O2 -DNDEBUG /work/$t.c -o $t.opt &&
    nm -u $t.san $t.opt > undefined && ! grep -E " vk[A-Z]" undefined &&
    readelf -d $t.san $t.opt > needed && ! grep -i vulkan needed &&
    echo "$t san" && ./$t.san && echo "$t opt" && ./$t.opt || exit 1
  done'

tree_digests "$e16_out" > "$evidence/e16-after.txt"
cmp -s "$evidence/e16-before.txt" "$evidence/e16-after.txt" || die "E16 output changed"
tree_digests "$ws/actual" | cmp -s - "$evidence/actual-built.txt" || die "E19 build changed after stage actual"
source_digests | cmp -s - "$evidence/sources.sha256" || die "sources changed during the run"
repo_status > "$evidence/git-after.txt"
cmp -s "$evidence/git-before.txt" "$evidence/git-after.txt" || die "repository status changed"
echo "e16-unchanged build-unchanged sources-unchanged repo-unchanged" | tee -a "$evidence/status.txt"
[ "$(grep -c ' exit=0$' "$evidence/status.txt")" -eq 6 ] || die "a stage failed; see the evidence logs"

# cases.sh accepts any non-empty list, so the case sets are closed here.
require_cases "$evidence/baseline/cases.jsonl" 38 "$(passed "$offline/evidence/final/cases.jsonl")" ||
  die "E17 baseline is not the recorded 38 cases, all passing"
require_cases "$evidence/e18/cases.jsonl" 39 "$(passed "$queue/evidence/final/e18/cases.jsonl")" ||
  die "E18 cases are not the recorded 39, all passing"
# E19's closed list and recorded events are checked independently of its C
# assertions; here only that every case ran and passed.
! grep -q -e '"pass":false' -e '"exit":' "$evidence/e19/cases.jsonl" &&
  [ "$(tail -n 1 "$evidence/e19/cases.jsonl")" = '{"cases":25,"failed":0}' ] ||
  die "E19 cases are not 25, all passing"
# Independent replays of the records, then the E19 replay's own sensitivity on
# mutated temporary copies. Their output is kept with the evidence.
replay() {
  log=$evidence/$1.txt
  shift
  status=0
  python3 "$@" > "$log" 2>&1 || status=$?
  cat "$log"
  [ "$status" -eq 0 ] || die "$1 failed on $2"
}
replay replay-e18 "$queue/verify.py" "$evidence/e18/cases.jsonl"
replay replay-e19 "$here/verify.py" "$evidence/e19/cases.jsonl"
replay mutations-e19 "$here/mutate.py" "$evidence/e19/cases.jsonl"
echo "run.sh: all stages passed"
