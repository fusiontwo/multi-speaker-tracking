#!/bin/bash
set -euo pipefail
d=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd "$d/../.." && pwd)
(cd "$d" && sha256sum -c frozen.sha256)
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TORIO_USE_FFMPEG_VERSION=5
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=2
# The user scope shares this foreground command's lifetime.
exec systemd-run --user --scope --quiet -p MemoryMax=4608M -p MemorySwapMax=0 -p CPUQuota=200% \
    taskset -c 8,9 timeout -k 3s 870s "$root/.artifacts/env/spatex-train-gpu/bin/python" -IB "$d/experiment.py"
