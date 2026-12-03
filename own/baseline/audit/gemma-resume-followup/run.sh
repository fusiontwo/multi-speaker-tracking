#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
base=$(cd -- "$here/../.." && pwd -P)
exec systemd-run --user --scope --quiet -p MemoryMax=6G -p MemorySwapMax=0 -p AllowedCPUs=8-9 \
  taskset -c 8,9 env CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  "$base/.artifacts/env/dixtral-gpu/bin/python" -I -B "$here/check.py"
