#!/bin/bash
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/variable
out=$(realpath "$base/.artifacts/outputs/spatex-ditd-fp32-b-20261203")
stage=$(cat "$src/ram-storage.path")
[[ $(stat -c %a "$stage") == 700 && $(stat -f -c %T "$stage") == tmpfs ]]
[[ $(systemctl --user show spatex-variable-fp32-b-1203 -p FreezerState --value) == frozen ]]
[[ $(systemctl --user show spatex-variable-ram-b-1203 -p ActiveState --value) == active ]]
awk '/MemAvailable/{exit !($2>=24*1024*1024)}' /proc/meminfo
mkdir -p "$stage/ten-share/10ch_unmatch" "$stage/ten-temp"
for f in "$stage/waves/10ch_unmatch/"*.json; do
    name=$(basename "$f" .json)
    for ext in npy json; do
        dest="$stage/ten-share/10ch_unmatch/$name.$ext"
        if [[ ! -e $dest && ! -L $dest ]]; then
            if [[ -L "$stage/waves/10ch_unmatch/$name.$ext" ]]; then
                ln -s "/tmp/fp32-b-original/10ch_unmatch/$name.$ext" "$dest"
            else
                ln "$stage/waves/10ch_unmatch/$name.$ext" "$dest"
            fi
        fi
    done
done
cp "$src/share_ten.py" "$stage/scripts/share_ten.py"
opts=(--die-with-parent --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp
      --ro-bind "$out" /tmp/fp32-b-original --bind "$stage" /tmp/fp32-b-stage
      --ro-bind "$stage/waves" /tmp/fp32-b-merged --bind "$stage/ten-share" "$out"
      --ro-bind "$stage/scripts" "$src" --bind "$stage/ten-temp" /tmp/cache --chdir "$base")
export TMPDIR=/tmp/cache XDG_CACHE_HOME=/tmp/cache CUDA_VISIBLE_DEVICES= TORIO_USE_FFMPEG_VERSION=5
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2
export DNNL_PRIMITIVE_CACHE_CAPACITY=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
exec taskset -c 4,5 bwrap "${opts[@]}" "$base/.artifacts/env/spatex-gpu-b/bin/python" -IB "$src/share_ten.py"
