#!/bin/bash
set -euo pipefail
main=spatex-variable-fp32-b-1203
root=.artifacts/outputs/spatex-ditd-fp32-b-20261203
while systemctl --user --quiet is-active "$main"; do
    if [[ $(systemctl --user show "$main" -p FreezerState --value) == running ]] &&
       (( $(find "$root/9ch_unmatch" -name '*.json' | wc -l) == 500 )) &&
       ! pgrep -f '[f]p32_b.py 9ch_unmatch$' > /dev/null; then
        break
    fi
    sleep 20
done
systemctl --user --quiet is-active "$main" || exit 0
export CUDA_VISIBLE_DEVICES= TORIO_USE_FFMPEG_VERSION=5 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export MALLOC_ARENA_MAX=2 DNNL_PRIMITIVE_CACHE_CAPACITY=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
exec timeout 4500 taskset -c 2,3 .artifacts/env/spatex-gpu-b/bin/python -IB audit/completion-20261203/variable/finish-ten.py
