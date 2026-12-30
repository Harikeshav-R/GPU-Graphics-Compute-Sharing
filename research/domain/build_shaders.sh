#!/usr/bin/env bash
# Compile the GLSL shaders to SPIR-V on a macOS workstation with the same pinned,
# checksummed glslang release as ../queue (private temporary directory; nothing is
# installed and no source leaves the machine). The target cluster has no GLSL
# compiler: stage the .spv files. The base pair is the frozen queue source.
set -euo pipefail
cd "$(dirname "$0")"

version=16.7.0
archive="glslang-$version-macos-universal-release.tar.gz"
digest=acda3719606175cb4617ef6b510ddf5048d46b9106c7c4482c377b176cb43972

umask 077
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL -o "$tmp/$archive" \
  "https://github.com/KhronosGroup/glslang/releases/download/$version/$archive"
echo "$digest  $tmp/$archive" | shasum -a 256 -c -
tar -xzf "$tmp/$archive" -C "$tmp"
glslang=$(find "$tmp" -path '*/bin/glslang' -print -quit)
[[ -n $glslang ]] || { echo "glslang binary not found in $archive" >&2; exit 1; }

"$glslang" --version
compile() { "$glslang" -V --target-env vulkan1.2 "$1" -o "$2"; }
compile ../queue/quad.vert base.vert.spv
compile ../queue/chain.frag base.frag.spv
compile clock.frag clock.frag.spv
compile wide.frag wide.frag.spv

# The clock shader must read the device-scope clock twice in SPIR-V (once per
# segment in the loop, once after it), with the loop read ahead of its uses.
"$glslang" -V --target-env vulkan1.2 -H clock.frag -o "$tmp/clock.spv" >clock.frag.spvasm
grep -nE 'Capability ShaderClockKHR|SPV_KHR_shader_clock|ReadClockKHR|LoopMerge' clock.frag.spvasm
[[ $(grep -c 'ReadClockKHR' clock.frag.spvasm) == 2 ]]
cmp "$tmp/clock.spv" clock.frag.spv

shasum -a 256 ../queue/quad.vert ../queue/chain.frag clock.frag wide.frag \
  base.vert.spv base.frag.spv clock.frag.spv wide.frag.spv | tee shaders.sha256
