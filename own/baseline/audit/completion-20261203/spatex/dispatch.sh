#!/bin/bash
set -euo pipefail
r=audit/completion-20261203
arm=${1:?corrected or all}
while systemctl --user --quiet is-active baseline-frozen-acceptance-1203-retry || ! awk '/MemAvailable/{exit !($2>=23*1024*1024)}' /proc/meminfo; do sleep 15; done
exec flock "$r/large-cpu-training.lock" env MATCHED_THROUGH_ARM="$arm" CUDA_VISIBLE_DEVICES= PRA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORIO_USE_FFMPEG_VERSION=5 MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1 DNNL_PRIMITIVE_CACHE_CAPACITY=1 /usr/bin/python3 -B "$r/spatex/host_guard.py" .artifacts/env/spatex-train-gpu/bin/python -IB "$r/spatex/paired_cpu.py"
