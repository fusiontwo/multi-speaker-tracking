#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/spatex
# The small forward-only release arm uses the two cores vacated by the completed SPATEX update.
while [[ ! -s "$r/scores.json" ]] || ! awk '/MemAvailable/{exit !($2>=18*1024*1024)}' /proc/meminfo; do sleep 15; done
exec env CUDA_VISIBLE_DEVICES= PRA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 TORIO_USE_FFMPEG_VERSION=5 MALLOC_ARENA_MAX=2 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1 DNNL_PRIMITIVE_CACHE_CAPACITY=1 .artifacts/env/spatex-train-gpu/bin/python -IB "$r/release85_cpu.py"
