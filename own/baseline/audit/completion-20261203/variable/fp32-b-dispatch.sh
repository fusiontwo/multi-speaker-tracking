#!/bin/bash
set -euo pipefail
v=audit/completion-20261203/variable
o=.artifacts/outputs/spatex-ditd-fp32-b-20261203
while [[ ! -s audit/spatex-ditd-followup/SHA256SUMS || ! -s "$o/9ch_unmatch/000000.json" || ! -s "$o/10ch_unmatch/000000.json" ]]; do sleep 30; done
if /usr/bin/python3 -IB "$v/fp32_b_result.py" admit; then
    :
else
    code=$?
    [[ $code == 3 ]] && exit 0
    exit "$code"
fi
export CUDA_VISIBLE_DEVICES= TORIO_USE_FFMPEG_VERSION=5 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export MALLOC_ARENA_MAX=2 DNNL_PRIMITIVE_CACHE_CAPACITY=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
py=.artifacts/env/spatex-gpu-b/bin/python
taskset -c 2,3 "$py" -IB "$v/fp32_b.py" 9ch_unmatch &
first=$!
taskset -c 4,5 "$py" -IB "$v/fp32_b.py" 10ch_unmatch &
second=$!
code=0
wait "$first" || code=$?
wait "$second" || code=$?
[[ $code == 0 ]] || exit "$code"
exec .artifacts/env/data/bin/python -IB "$v/fp32_b_result.py" verify
