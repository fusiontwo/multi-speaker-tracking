#!/bin/bash
set -eu
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TORIO_USE_FFMPEG_VERSION=5
for arm in single paired corrected; do
  taskset -c 4,5 .artifacts/env/spatex-train-gpu/bin/python -IB audit/resolution-20261207/spatex_current.py "$arm"
done
