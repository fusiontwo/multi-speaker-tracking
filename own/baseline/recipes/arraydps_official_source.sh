#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(realpath "$base/.artifacts")
repo="$r/src/arraydps"
rev=750ac2b7c75458f4ca5bad203dafda528f575e55
test "$(git -C "$repo" rev-parse HEAD)" = "$rev"
for variant in paper equations; do
    prepared="$r/src/arraydps-$variant"
    patch="$base/patches/arraydps-sampler-import.patch"
    if test "$variant" = equations; then
        patch="$base/patches/arraydps-paper-equations.patch"
    fi
    if ! test -d "$prepared"; then
        git -C "$repo" worktree add --detach "$prepared" "$rev"
    fi
    test "$(git -C "$prepared" rev-parse HEAD)" = "$rev"
    if git -C "$prepared" apply --check "$patch" 2>/dev/null; then
        git -C "$prepared" apply "$patch"
    fi
    git -C "$prepared" diff | cmp - "$patch"
done
