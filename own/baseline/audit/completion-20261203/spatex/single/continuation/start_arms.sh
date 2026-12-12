#!/bin/bash
set -euo pipefail
unit=spatex-fixed4-single-arm-completion-1203
if systemctl --user --quiet is-active "$unit"; then
    systemctl --user show "$unit" -p ActiveState -p InvocationID
    exit 0
fi
if systemctl --user --quiet is-failed "$unit"; then systemctl --user reset-failed "$unit"; fi
exec systemd-run --user --collect --unit="$unit" --working-directory="$PWD" -p Nice=12 -p MemoryMax=10G -p MemorySwapMax=0 \
    /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=2 \
    TORIO_USE_FFMPEG_VERSION=5 MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 \
    DNNL_PRIMITIVE_CACHE_CAPACITY=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=1 \
    /usr/bin/python3 -IB audit/completion-20261203/spatex/single/continuation/complete_arms.py
