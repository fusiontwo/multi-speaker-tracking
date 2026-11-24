#!/usr/bin/env bash
# Test tracked source in an empty checkout; mount the separately verified corpora and native libraries.
set -euo pipefail
revision=$(git rev-parse "${1:?Git revision}^{commit}")
dest=$(realpath -m "${2:?new empty checkout}")
log=$(realpath -m "${3:?pytest log}")
base=$(pwd)
repo=$(git rev-parse --show-toplevel)
prefix=$(git rev-parse --show-prefix)
prefix=${prefix%/}
mkdir "$dest"
mapfile -t files < <(git -C "$repo" ls-tree --name-only "$revision:$prefix" |
  awk '$0!="results" && $0!="data_external" && $0!="checkpoints" && $0!="vendor"')
paths=()
for name in "${files[@]}"; do paths+=("$prefix/$name"); done
# Keep committed LFS pointers in this source checkout. The model tests read the
# separately verified checkpoints below, not the packaged distribution tarball.
GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" archive "$revision" "${paths[@]}" | tar -xC "$dest"
sub="$dest/$prefix"
for name in results data_external checkpoints vendor; do ln -s "$base/$name" "$sub/$name"; done
mkdir -p "$sub/.runtime"
ln -s "$base/.runtime/spatialnet_dependencies" "$sub/.runtime/spatialnet_dependencies"
ln -s "$base/.runtime/spatiospectral" "$sub/.runtime/spatiospectral"
for dir in ../acoustic-spatial-linguistic*/; do ln -s "$(realpath "$dir")" "$sub/../$(basename "$dir")"; done
ln -s "$repo/motivation_exp" "$dest/motivation_exp"
{
    echo "Revision $revision"
    "$base/.venv/bin/python" --version
    bash scripts/run_rebuild_guarded.sh env PYTHONPATH="$sub/.runtime/spatialnet_dependencies" \
      bash -c 'cd "$1" && exec "$2" -m pytest -q -rs' _ "$sub" "$base/.venv/bin/python"
} > "$log" 2>&1
