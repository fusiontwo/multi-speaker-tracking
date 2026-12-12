#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/spatex/single
out=.artifacts/outputs/spatex-fixed4-single-radial-20261203/native-cuda
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORIO_USE_FFMPEG_VERSION=5 CUDA_VISIBLE_DEVICES=0
for n in 64 512; do
  for arm in original radial; do
    [[ -s "$out/$arm/done.json" ]] && continue
    flock -n .artifacts/large-gpu.lock flock -n .artifacts/dicow-second-gpu.lock taskset -c 4,5 .artifacts/env/spatex-train-gpu/bin/python -IB "$r/continuation/cuda_native.py" "$arm" "$n"
  done
done
if [[ ! -s "$out/release/done.json" ]]; then
  flock -n .artifacts/large-gpu.lock flock -n .artifacts/dicow-second-gpu.lock taskset -c 4,5 .artifacts/env/spatex-train-gpu/bin/python -IB "$r/continuation/cuda_native.py" release 512
fi
python3 -IB "$r/training_route.py" advance
echo '{}' > audit/final-20261206/spx-gates-finished.json
