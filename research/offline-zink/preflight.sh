#!/bin/sh
# Fail closed unless this process is confined: no GPU or DRM nodes, no Vulkan
# manifests, no network route, no capabilities, no preload.
set -eu
die() { echo "preflight: $*" >&2; exit 1; }

for node in /dev/dri /dev/dxg /dev/kfd /dev/nvidia*; do
  [ ! -e "$node" ] || die "device node $node"
done
for dir in /etc/vulkan /usr/share/vulkan /usr/local/etc/vulkan /usr/local/share/vulkan; do
  [ -d "$dir" ] || continue
  [ -z "$(find "$dir" -path '*.d/*' -name '*.json')" ] || die "Vulkan manifest under $dir"
done
[ "$(wc -l < /proc/net/route)" -le 1 ] || die "network route present"
grep -q '^CapEff:[[:space:]]*0*$' /proc/self/status || die "capabilities present"
grep -q '^NoNewPrivs:[[:space:]]*1$' /proc/self/status || die "new privileges allowed"
[ ! -e /etc/ld.so.preload ] || die "/etc/ld.so.preload exists"
for name in LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH ZINK_DEBUG VK_ICD_FILENAMES VK_DRIVER_FILES; do
  ! printenv "$name" >/dev/null || die "$name is set"
done
echo "preflight: ok nproc=$(nproc) cpu.max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo unknown)"
