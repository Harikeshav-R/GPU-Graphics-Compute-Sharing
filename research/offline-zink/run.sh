#!/bin/sh
# E17 offline run, from the host:
#   sh run.sh /abs/e16-output /abs/empty-workspace
# Two confined containers: the unaltered E16 load-provenance checks, then a
# separate synthetic build (on a clone of the E16 output) and its cases.
# Needs macOS (APFS clone, shasum) and the pinned local toolchain image.
set -eu

image=sha256:93bf736d471358db9a5d80553506c13000880f0d2a7b134357482c70ecb9b470

die() { echo "run.sh: $*" >&2; exit 1; }

[ $# -eq 2 ] || die "usage: run.sh /abs/e16-output /abs/empty-workspace"
e16=$1
ws=$2
for path in "$e16" "$ws"; do
  case $path in *,*) die "comma in path" ;; /*) ;; *) die "path is not absolute" ;; esac
  [ -d "$path" ] || die "no such directory"
done
[ -z "$(ls -A "$ws")" ] || die "workspace is not empty"
work=$(cd "$(dirname "$0")" && pwd)
e16=$(cd "$e16" && pwd -P)
ws=$(cd "$ws" && pwd -P)
case $ws/ in "$e16"/*) die "workspace is inside the E16 output" ;; esac
[ "$(docker image inspect --format '{{.Id}}' "$image")" = "$image" ] || die "pinned image is missing"

out=$ws/out
evidence=$ws/evidence
mkdir "$out" "$evidence"

# The installed E16 artifacts this run is about.
(cd "$e16/install" && shasum -a 256 -c - <<'SUMS'
b0ecba992fbb32436c60e2a5fca65dfe8e3df61d863f8aca4aff731d81b37bbf  lib/libEGL_mesa.so.0.0.0
ee6356c1eb2bfcf1e38995a7f819dd67495822e695ba82a46a410598d94f7b55  lib/libgallium-24.2.8.so
4b732020ecd0cb43d89cf832c505133a79d5749fb3f7e23a404a8d62e3ec58f8  lib/libglapi.so.0.0.0
fc4a5f67d4b79fe67823a760e3ba6d330dc3e423a026f75a93ccbce7e8adeb28  share/glvnd/egl_vendor.d/50_mesa.json
SUMS
) > "$evidence/e16-pins.txt" || die "E16 artifacts differ from the pinned build"

# One digest over file hashes and link targets, by relative path.
digest() {
  sum=$(LC_ALL=C sort | while IFS= read -r file; do
    if [ -L "$file" ]; then echo "L $file $(readlink "$file")"; else shasum -a 256 "$file"; fi
  done | shasum -a 256)
  echo "${sum%% *}  $1"
}
# tree_digests ROOT. "build-used" covers what the incremental build can read
# (objects, archives, libraries, generated sources, ninja and meson state);
# the whole build tree also holds logs, so its digest is only recorded.
tree_digests() {
  (cd "$1" && for tree in install mesa-24.2.8 inputs build; do
    find "$tree" \( -type f -o -type l \) | digest "$tree"
  done && find build \( -type f -o -type l \) \( -name '*.[cho]' -o -name '*.cpp' -o -name '*.a' \
      -o -name '*.so*' -o -name build.ninja -o -name compile_commands.json \
      -o -path 'build/meson-private/*.dat' -o -path build/meson-private/cmd_line.txt \) |
    digest build-used)
}
# require_pins FILE: the trusted bytes of every tree that is used.
require_pins() {
  while read -r pin; do
    grep -qxF "$pin" "$1" || die "tree differs from the pinned E16 build: ${pin##* }"
  done <<'PINS'
bc6680a86402aa18482079463623348b95a516632881f6dd8263c727eb27725f  install
3bdf2c440f8999a543596b41b2606314152892a57c01273c107844f95cff4210  mesa-24.2.8
39a44031558d241f9187e658b59d7a0adade22c921a420f5908435006a9ca997  inputs
5cb43abdb25f6bfb8e74d4ecd5e0d6b53a6703167c3f6cbafb977afae15dff70  build-used
PINS
}
source_digests() {
  (cd "$work" && find . -path ./evidence -prune -o -type f -print | LC_ALL=C sort |
    while IFS= read -r file; do shasum -a 256 "$file"; done)
}
tree_digests "$e16" > "$evidence/e16-before.txt"
require_pins "$evidence/e16-before.txt"
source_digests > "$evidence/sources.sha256"
echo "$image" > "$evidence/image.txt"

# APFS clone: writable, with mtimes kept so ninja rebuilds only what changes.
cp -Rpc "$e16/." "$out/"
# Check the copy that is actually built, before anything runs on it.
tree_digests "$out" > "$evidence/clone.txt"
require_pins "$evidence/clone.txt"

# stage NAME 'command' [extra docker create arguments]
stage() {
  name=$1
  command=$2
  shift 2
  id=$(docker create --platform linux/arm64 --pull never \
    --network none --ipc private --read-only --tmpfs /tmp:rw,nosuid,nodev,exec,size=1g \
    --cap-drop ALL --security-opt no-new-privileges \
    --cpus 2 --memory 4g --memory-swap 4g --pids-limit 512 --ulimit core=0 \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e LC_ALL=C.UTF-8 -e PYTHONDONTWRITEBYTECODE=1 \
    --mount "type=bind,src=$e16,dst=/e16,readonly" \
    --mount "type=bind,src=$work,dst=/work,readonly" \
    --workdir /work "$@" \
    "$image" timeout 1200 sh -c "sh /work/preflight.sh && $command")
  # Confinement as the daemon records it, without host paths.
  docker inspect --format 'network={{.HostConfig.NetworkMode}} privileged={{.HostConfig.Privileged}} devices={{json .HostConfig.Devices}} capadd={{json .HostConfig.CapAdd}} capdrop={{json .HostConfig.CapDrop}} readonly_rootfs={{.HostConfig.ReadonlyRootfs}} security={{json .HostConfig.SecurityOpt}} nanocpus={{.HostConfig.NanoCpus}} memory={{.HostConfig.Memory}} pids={{.HostConfig.PidsLimit}}
{{range .Mounts}}mount {{.Destination}} rw={{.RW}}
{{end}}' "$id" > "$evidence/$name.inspect.txt"
  status=0
  docker start --attach "$id" > "$evidence/$name.log" 2>&1 || status=$?
  docker rm --force "$id" >/dev/null
  echo "$name exit=$status" | tee -a "$evidence/status.txt"
}

stage load 'sh /work/load.sh /e16/install'
# The synthetic stage runs even after a load failure, so both are recorded.
stage synthetic 'sh /work/build-synthetic.sh' \
  --mount "type=bind,src=$out,dst=/out" \
  --mount "type=bind,src=$evidence,dst=/evidence"

tree_digests "$e16" > "$evidence/e16-after.txt"
cmp -s "$evidence/e16-before.txt" "$evidence/e16-after.txt" || die "E16 output changed"
source_digests | cmp -s - "$evidence/sources.sha256" || die "sources changed during the run"
echo "e16-unchanged sources-unchanged" | tee -a "$evidence/status.txt"
[ "$(grep -c ' exit=0$' "$evidence/status.txt")" -eq 2 ] || die "a stage failed; see the evidence logs"
