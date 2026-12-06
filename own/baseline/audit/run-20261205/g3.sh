#!/bin/bash
set -eu
r=audit/completion-20261203/variable
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5
exec 7<.artifacts/large-gpu.lock
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 7 && flock -n 8 || exit 75
py=.artifacts/env/spatex-gpu/bin/python
for pair in gpu_factorial:gpu-factorial stages:stages full_precision:full-precision; do
  if [[ ! -s "$r/${pair#*:}.json" ]]; then taskset -c 6,7 "$py" -IB "$r/${pair%:*}.py"; fi
done
