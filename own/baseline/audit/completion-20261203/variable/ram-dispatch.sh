#!/bin/bash
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/variable
out=$(realpath "$base/.artifacts/outputs/spatex-ditd-fp32-b-20261203")
stage=${1:?private tmpfs work directory}
primary=spatex-variable-fp32-b-1203
[[ $(stat -f -c %T "$stage") == tmpfs ]]
# Under recording pressure the Gemma panel and matched fixed4 take precedence.
while [[ ! -s "$base/audit/completion-20261203/spatex/paired-ram-verified.json" ]] ||
      ! awk '/MemAvailable/{exit !($2>=23*1024*1024)}' /proc/meminfo; do
    [[ $(systemctl --user show "$primary" -p FreezerState --value) == frozen ]] || exit 0
    sleep 15
done
[[ $(systemctl --user show "$primary" -p FreezerState --value) == frozen ]] || exit 0
/usr/bin/python3 -IB "$src/ram_storage.py" "$stage"
opts=(--die-with-parent --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp
      --ro-bind "$out" /tmp/fp32-b-original --bind "$stage/waves" "$out"
      --bind "$stage/scripts" "$src" --bind "$stage/temp" /tmp/cache --chdir "$base")
export TMPDIR=/tmp/cache XDG_CACHE_HOME=/tmp/cache CUDA_VISIBLE_DEVICES= TORIO_USE_FFMPEG_VERSION=5
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2
export DNNL_PRIMITIVE_CACHE_CAPACITY=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
# Run one model at a time. Use its two cores from the original B registration.
for subset in 9ch_unmatch 10ch_unmatch; do
    cpus=2,3
    [[ $subset == 9ch_unmatch ]] || cpus=4,5
    taskset -c "$cpus" bwrap "${opts[@]}" "$base/.artifacts/env/spatex-gpu-b/bin/python" -IB "$src/fp32_b_ram.py" "$subset"
done
taskset -c 2,3 bwrap "${opts[@]}" "$base/.artifacts/env/data/bin/python" -IB "$src/fp32_b_result.py" verify
/usr/bin/python3 -IB "$src/ram_commit.py" "$stage" --verified
