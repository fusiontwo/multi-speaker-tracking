#!/bin/bash
# Finish only the bounded CPU holdout while its ordinary service preserves its place.
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/spatex
stage=${1:?private tmpfs work directory}
[[ $(stat -f -c %T "$stage") == tmpfs && -O "$stage" && $(stat -c %a "$stage") == 700 ]]
[[ $(systemctl --user show spatex-cpu-checkpointed-controls-1203 -p FreezerState --value) == frozen ]]
mkdir -p "$stage/view" "$stage/temp"
cp "$src/paired_cpu.py" "$src/registration.md" "$src/holdout_readback.py" "$src/release85-holdout.json" "$stage/view/"
for arm in corrected standard paired release85; do
    mkdir -p "$stage/view/$arm"
    cp "$src/$arm"/dev-*.json "$stage/view/$arm/"
    if [[ $arm != release85 ]]; then
        cp "$src/$arm/trained.json" "$src/$arm/updates.json" "$stage/view/$arm/"
        ln -sf "/tmp/fixed4-source/$arm/endpoint.pt" "$stage/view/$arm/endpoint.pt"
    fi
done
opts=(--die-with-parent --ro-bind / / --dev /dev
      --proc /proc --tmpfs /tmp --ro-bind "$src" /tmp/fixed4-source
      --bind "$stage/view" "$src" --bind "$stage/temp" /tmp/fixed4-cache --chdir "$base")
export TMPDIR=/tmp/fixed4-cache XDG_CACHE_HOME=/tmp/fixed4-cache CUDA_VISIBLE_DEVICES=
export PRA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TORIO_USE_FFMPEG_VERSION=5 MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=1 DNNL_PRIMITIVE_CACHE_CAPACITY=1 MATCHED_THROUGH_ARM=paired
bwrap "${opts[@]}" "$base/.artifacts/env/spatex-train-gpu/bin/python" -IB "$src/paired_cpu.py"
bwrap "${opts[@]}" /usr/bin/python3 -IB "$src/holdout_readback.py"
