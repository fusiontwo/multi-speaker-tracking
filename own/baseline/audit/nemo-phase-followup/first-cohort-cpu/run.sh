#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../../.." && pwd)
exec systemd-run --user --quiet --wait --pipe --collect --expand-environment=no \
    -p MemoryMax=4608M -p MemorySwapMax=0 -p AllowedCPUs=8,9 -p CPUQuota=200% \
    /usr/bin/taskset -c 8,9 /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    MALLOC_ARENA_MAX=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 PYTHONHASHSEED=1741 "$base/.artifacts/env/nemotron-official-cu13/bin/python" \
    -Bu "$here/check.py" "$@"
