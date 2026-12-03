#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
base=$(cd -- "$here/../../.." && pwd -P)
exec systemd-run --user --scope --quiet -p MemoryMax=6G -p MemorySwapMax=0 -p AllowedCPUs=8-9 \
  timeout -k 10 900 taskset -c 8,9 env CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 \
  "$base/.artifacts/env/phasecoder-gpu/bin/python" -I -B "$here/encode.py"
