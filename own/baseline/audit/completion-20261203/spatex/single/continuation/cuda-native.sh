#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/spatex/single/continuation
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORIO_USE_FFMPEG_VERSION=5
if [[ ${SPATEX_REUSE_MATCHED_ROUTING:-0} != 1 ]]; then
    env CUDA_VISIBLE_DEVICES= SPATEX_TEST_NATIVE_LOADER=1 .artifacts/env/spatex-train-gpu/bin/python -IB tests/test_spatex_gate4_boundaries.py
fi
for n in 64 512; do
    for arm in original radial; do
        flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock taskset -c 4,5 .artifacts/env/spatex-train-gpu/bin/python -IB "$r/cuda_native.py" "$arm" "$n"
    done
done
flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock taskset -c 4,5 .artifacts/env/spatex-train-gpu/bin/python -IB "$r/cuda_native.py" release 512
python3 -IB "$r/../training_route.py" advance
