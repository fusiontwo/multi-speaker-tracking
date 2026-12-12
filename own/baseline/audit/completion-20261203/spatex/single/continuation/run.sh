#!/bin/bash
set -euo pipefail
r=audit/completion-20261203
while ! awk '/MemAvailable/{exit !($2>=23*1024*1024)}' /proc/meminfo || (( $(df -B1 --output=avail . | tail -1)<42600000000 )); do sleep 20; done
export CUDA_VISIBLE_DEVICES= PRA_NUM_THREADS=2 TORIO_USE_FFMPEG_VERSION=5 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 DNNL_PRIMITIVE_CACHE_CAPACITY=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
exec flock "$r/large-cpu-training.lock" timeout 10800 /usr/bin/python3 -B "$r/spatex/host_guard.py" .artifacts/env/spatex-train-gpu/bin/python -IB "$r/spatex/single/continuation/run.py"
