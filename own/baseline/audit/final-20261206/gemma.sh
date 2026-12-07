#!/bin/bash
set -eu
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
taskset -c 6,7 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PRA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/final-20261206/gemma_pairs.py
if [ ! -s audit/resolution-20261207/gemma-t1-bearings.json ]; then
  taskset -c 6,7 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PRA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/resolution-20261207/gemma_t1_bearings.py
fi
exec taskset -c 6,7 env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TORIO_USE_FFMPEG_VERSION=5 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .artifacts/env/dixtral-gpu/bin/python -IB audit/final-20261206/gemma.py
