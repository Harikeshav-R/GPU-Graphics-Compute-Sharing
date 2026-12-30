#!/usr/bin/env bash
# Compile the GLSL shaders to SPIR-V on a macOS workstation with a pinned, checksummed
# glslang release fetched into a private temporary directory (nothing is installed and
# no source leaves the machine). The target cluster has no GLSL compiler: stage the .spv files.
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
for shader in quad.vert chain.frag; do
  "$glslang" -V --target-env vulkan1.2 "$shader" -o "$shader.spv"
done
shasum -a 256 quad.vert chain.frag quad.vert.spv chain.frag.spv | tee shaders.sha256
