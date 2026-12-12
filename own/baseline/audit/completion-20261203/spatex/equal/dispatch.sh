#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/spatex
while [[ ! -s "$r/release85-holdout.json" ]] || ! awk '/MemAvailable/{exit !($2>=19*1024*1024)}' /proc/meminfo; do sleep 25; done
test "$(df -B1 --output=avail . | tail -1)" -gt 42500000000
exec timeout 7200 env CUDA_VISIBLE_DEVICES= PRA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 TORIO_USE_FFMPEG_VERSION=5 MALLOC_ARENA_MAX=2 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1 DNNL_PRIMITIVE_CACHE_CAPACITY=1 .artifacts/env/spatex-train-gpu/bin/python -IB "$r/equal/run.py"
