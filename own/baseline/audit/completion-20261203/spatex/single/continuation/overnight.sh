#!/bin/bash
set -eu
d=audit/completion-20261203/spatex/single/continuation
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=2
export TORIO_USE_FFMPEG_VERSION=5 MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
export DNNL_PRIMITIVE_CACHE_CAPACITY=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
p=.artifacts/env/spatex-train-gpu/bin/python
for arm in original radial; do
    for phase in train evaluate; do
        taskset -c 4,5 "$p" -IB "$d/matched_arm.py" --arm "$arm" --phase "$phase"
    done
done
taskset -c 4,5 "$p" -IB "$d/run.py"
python3 -IB "$d/recheck.py"
