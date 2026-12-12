#!/bin/bash
set -eu
for arm in release direction zero; do
    flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock \
        taskset -c 4,5 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=2 \
        CUBLAS_WORKSPACE_CONFIG=:4096:8 TORIO_USE_FFMPEG_VERSION=5 \
        .artifacts/env/spatex-train-gpu/bin/python -IB audit/completion-20261203/spatex/single/functional.py "$arm"
done
