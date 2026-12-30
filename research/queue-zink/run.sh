#!/bin/sh
# E18 offline run, from the host:
#   sh run.sh /abs/e16-output /abs/mesa-24.2.8.tar.xz /abs/empty-workspace
# CPU only, in the E17 confinement: rebuild the patched Zink with the E18 delta
# on a clone of the E16 output, then check that build. E16 and E17 files are
# read, never changed; staged copies exist only in the workspace.
#   actual    E16 build.sh on the composed patch (the real E18 libraries)
#   load      E17 load controls on those libraries
#   baseline  unchanged E17 synthetic build and cases
#   e18       the same build with the E18 fake Vulkan and cases
#   unit      test_queue.c on e18_queue.h, sanitized and optimized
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
private=$here/../private-zink
offline=$(cd "$here/../offline-zink" && pwd)
e16_out=$(cd "$e16_out" && pwd -P)
ws=$(cd "$ws" && pwd -P)
case $ws/ in "$e16_out"/*) die "workspace is inside the E16 output" ;; esac
[ "$(docker image inspect --format '{{.Id}}' "$image")" = "$image" ] || die "pinned image is missing"
for name in e18_queue.h mesa-e18.patch e18_synth.h e18_vk.c e18_test.c test_queue.c verify.py; do
  [ -f "$here/$name" ] || die "missing $name"
done

# Frozen inputs: the E16 recipe and archive, and the E17 sources as they ran.
echo "999d0a854f43864fc098266aaf25600ce7961318a1e2e358bff94a7f53580e30  $tarball" |
  shasum -a 256 -c - >/dev/null || die "tarball SHA-256 mismatch"
(cd "$private" && shasum -a 256 -c - >/dev/null <<'SUMS'
1e7e715c6318db722ca22344cd6a7012eabad3b4d05d68c4acb0a4439ffd924f  mesa.patch
acb57ff6ee2f0f76d9e11dafbb3810db92a82d73797a55d4272d585b7f9aa386  e16_gate.h
86bb2a4eee5e14e5e4ab90dc67759403be63efc59ff83d868bc9469e1ce218e6  build.sh
SUMS
) || die "E16 recipe changed"
echo "d792f506d0840915d7f597dbd6bf2d0abad7df300b44008b386d74fb60043c9b  $offline/evidence/final/sources.sha256" |
  shasum -a 256 -c - >/dev/null || die "E17 source record changed"
(cd "$offline" && shasum -a 256 -c evidence/final/sources.sha256 >/dev/null) || die "E17 sources changed"

# digest, tree_digests and the confined stage(), taken from the pinned E17 run.sh.
eval "$(sed -n '/^digest() {/,/^}/p; /^tree_digests() {/,/^}/p; /^stage() {/,/^}/p' "$offline/run.sh")"

evidence=$ws/evidence
mkdir "$evidence" "$evidence/baseline" "$evidence/e18" \
  "$ws/actual" "$ws/synth-baseline" "$ws/synth-e18" \
  "$ws/work-actual" "$ws/work-load" "$ws/work-e18" "$ws/work-unit"
echo "$image" > "$evidence/image.txt"
repo_status() { git -C "$here" status --porcelain; }
repo_status > "$evidence/git-before.txt"
source_digests() {
  (cd "$here/.." && find private-zink offline-zink queue-zink -path '*/evidence' -prune -o -type f -print |
    LC_ALL=C sort | while IFS= read -r file; do shasum -a 256 "$file"; done)
}
source_digests > "$evidence/sources.sha256"

# The E16 output must be the tree E17 ran on; so must the clone that is built.
# "build" is the whole build tree, ninja's .ninja_deps and .ninja_log included.
pinned() { grep -E '  (install|mesa-24\.2\.8|inputs|build|build-used)$' "$1"; }
tree_digests "$e16_out" > "$evidence/e16-before.txt"
[ "$(pinned "$evidence/e16-before.txt")" = "$(pinned "$offline/evidence/final/e16-before.txt")" ] ||
  die "E16 output differs from the E17 record"
cp -Rpc "$e16_out/." "$ws/actual/"
tree_digests "$ws/actual" > "$evidence/clone.txt"
[ "$(pinned "$evidence/clone.txt")" = "$(pinned "$evidence/e16-before.txt")" ] || die "bad clone"

# --- actual: E16 patch, E18 delta, then the new header as a file creation.
cp "$private/build.sh" "$private/e16_gate.h" "$offline/preflight.sh" "$ws/work-actual/"
zink=src/gallium/drivers/zink
cp "$here/mesa-e18.patch" "$evidence/delta.patch"
status=0
diff -u --label /dev/null --label "b/$zink/e18_queue.h" /dev/null "$here/e18_queue.h" \
  >> "$evidence/delta.patch" || status=$?
[ "$status" -eq 1 ] || die "could not express e18_queue.h as a patch"
cat "$private/mesa.patch" "$evidence/delta.patch" > "$ws/work-actual/mesa.patch"

e16=$e16_out
work=$ws/work-actual
# After the build, ninja must record the new header for the zink_screen object
# itself, not merely for some object.
stage actual 'sh /work/build.sh /in/mesa.tar.xz /out &&
  obj=$(ninja -C /out/build -t targets all | sed -n "s|^\([^:]*zink_screen\.c\.o\):.*|\1|p") &&
  [ -n "$obj" ] &&
  ninja -C /out/build -t deps "$obj" > /tmp/deps && cat /tmp/deps &&
  grep -q "(VALID)" /tmp/deps && grep -q "zink/e18_queue\.h" /tmp/deps' \
  --mount "type=bind,src=$tarball,dst=/in/mesa.tar.xz,readonly" \
  --mount "type=bind,src=$ws/actual,dst=/out"
grep -qx 'actual exit=0' "$evidence/status.txt" || die "actual build failed; see actual.log"

# build.sh replaces exactly the files that differ from E16: the delta's files.
[ "$(sed -n 's/^updated //p' "$evidence/actual.log" | LC_ALL=C sort)" = \
  "$(sed -n 's|^+++ b/\([^[:space:]]*\).*|\1|p' "$evidence/delta.patch" | LC_ALL=C sort)" ] ||
  die "rebuilt sources are not the delta's files"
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
# The hashes are now the candidate's own, so its messages must not say E16:
# they show the same bytes before and after the arms, nothing about origin.
sed 's/e16-hashes=ok/candidate-hashes=ok/; s/E16 hash mismatch/candidate hash mismatch/' \
  "$ws/work-load/load.sh" > "$ws/load.tmp"
mv "$ws/load.tmp" "$ws/work-load/load.sh"
grep -q 'candidate-hashes=ok' "$ws/work-load/load.sh" || die "load.sh not relabelled"
! grep -q -e 'e16-hashes' -e 'E16 hash mismatch' "$ws/work-load/load.sh" || die "load.sh not relabelled"

e16=$ws/actual
work=$ws/work-load
stage load 'sh /work/load.sh /e16/install'

# --- baseline: E17's synthetic stage exactly as it is, on the E18 sources.
cp -Rpc "$ws/actual/." "$ws/synth-baseline/"
work=$offline
stage baseline 'sh /work/build-synthetic.sh' \
  --mount "type=bind,src=$ws/synth-baseline,dst=/out" \
  --mount "type=bind,src=$evidence/baseline,dst=/evidence"

# --- e18: the same scripts; only the fake Vulkan and test program differ. They
# take the names build-synthetic.sh and cases.sh compile, and include the E17
# originals, staged beside them as *_base.c.
for name in preflight.sh build-synthetic.sh wrap.sh cases.sh e17_seam.h e17_synth.h e17_maps.h e17_drm.c; do
  cp "$offline/$name" "$ws/work-e18/"
done
cp "$here/e18_synth.h" "$here/e18_queue.h" "$ws/work-e18/"
cp "$offline/e17_vk.c" "$ws/work-e18/e17_vk_base.c"
cp "$offline/e17_test.c" "$ws/work-e18/e17_test_base.c"
cp "$here/e18_vk.c" "$ws/work-e18/e17_vk.c"
cp "$here/e18_test.c" "$ws/work-e18/e17_test.c"
cp -Rpc "$ws/actual/." "$ws/synth-e18/"
work=$ws/work-e18
stage e18 'sh /work/build-synthetic.sh' \
  --mount "type=bind,src=$ws/synth-e18,dst=/out" \
  --mount "type=bind,src=$evidence/e18,dst=/evidence"

# --- unit: fake dispatch only, against the pinned E16 Vulkan headers.
cp "$offline/preflight.sh" "$here/e18_queue.h" "$here/test_queue.c" "$ws/work-unit/"
work=$ws/work-unit
stage unit 'cd /tmp &&
  flags="-std=c11 -Wall -Wextra -Werror -pedantic -I/e16/mesa-24.2.8/include" &&
  cc $flags -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all /work/test_queue.c -o san &&
  cc $flags -O2 -DNDEBUG /work/test_queue.c -o opt &&
  nm -u san opt > undefined && ! grep -E " vk[A-Z]" undefined &&
  readelf -d san opt > needed && ! grep -i vulkan needed &&
  ./san && ./opt'

tree_digests "$e16_out" > "$evidence/e16-after.txt"
cmp -s "$evidence/e16-before.txt" "$evidence/e16-after.txt" || die "E16 output changed"
tree_digests "$ws/actual" | cmp -s - "$evidence/actual-built.txt" || die "E18 build changed after stage actual"
source_digests | cmp -s - "$evidence/sources.sha256" || die "sources changed during the run"
repo_status > "$evidence/git-after.txt"
cmp -s "$evidence/git-before.txt" "$evidence/git-after.txt" || die "repository status changed"
echo "e16-unchanged build-unchanged sources-unchanged repo-unchanged" | tee -a "$evidence/status.txt"
[ "$(grep -c ' exit=0$' "$evidence/status.txt")" -eq 5 ] || die "a stage failed; see the evidence logs"
# cases.sh accepts any non-empty list, so the case sets are closed here: every
# expected case once, in order, passing, and a matching summary.
passed() { sed -n 's/^{"case":"\([^"]*\)","pass":true,.*/\1/p' "$1"; }
# require_cases RECORDS COUNT NAMES (one name per line)
require_cases() {
  [ "$(printf '%s\n' "$3" | grep -c .)" -eq "$2" ] &&
    [ "$(passed "$1")" = "$3" ] &&
    ! grep -q -e '"pass":false' -e '"exit":' "$1" &&
    [ "$(tail -n 1 "$1")" = "{\"cases\":$2,\"failed\":0}" ]
}
require_cases "$evidence/baseline/cases.jsonl" 38 "$(passed "$offline/evidence/final/cases.jsonl")" ||
  die "E17 baseline is not the recorded 38 cases, all passing"
require_cases "$evidence/e18/cases.jsonl" 39 "$(printf '%s\n' \
  off-default off-a100 off-nothing-offered \
  basic a100 compute-family-first first-of-two-compute video-families-ignored \
  sparse-after-compute sparse-collision-merged sparse-collision-skipped empty-compute-skipped \
  sparse-collision-single no-compute-only-family two-graphics-families compute-family-empty \
  no-graphics-family extension-absent extension-revision-1 extension-revision-3 \
  extension-count-fails extension-fill-fails extension-count-changes feature-false bda-missing \
  refusal-is-final \
  request-empty request-0 request-2 request-11 request-true \
  gate-libgl-software gate-instance-fails gate-cpu-device gate-uuid-unset gate-wrong-uuid \
  gate-no-drm-extension gate-plural-late gate-swapped-late)" ||
  die "E18 cases are not the expected 39, all passing"
# Independent reduction of the recorded vkCreateDevice requests.
python3 "$here/verify.py" "$evidence/e18/cases.jsonl" || die "recorded requests failed verify.py"
echo "run.sh: all stages passed"
