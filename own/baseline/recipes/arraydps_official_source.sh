#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(realpath "$base/.artifacts")
repo="$r/src/arraydps"
prepared="$r/src/arraydps-paper"
rev=750ac2b7c75458f4ca5bad203dafda528f575e55
test "$(git -C "$repo" rev-parse HEAD)" = "$rev"
if ! test -d "$prepared"; then
    git -C "$repo" worktree add --detach "$prepared" "$rev"
fi
test "$(git -C "$prepared" rev-parse HEAD)" = "$rev"
patch="$base/patches/arraydps-sampler-import.patch"
if git -C "$prepared" apply --check "$patch" 2>/dev/null; then
    git -C "$prepared" apply "$patch"
fi
git -C "$prepared" diff --exit-code --quiet -- . ':(exclude)src/sampler_spatial_v1_reverb_iva_8kHz.py'
git -C "$prepared" diff -- src/sampler_spatial_v1_reverb_iva_8kHz.py | cmp - "$patch"
