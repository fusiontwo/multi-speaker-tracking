#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "$0")" && pwd -P)
python="$directory/../../.artifacts/env/dicow-independent/bin/python"
exec systemd-run --user --no-block --unit=dicow-direct-reaudit-20261203-retry \
    --description="Independent CPU re-score for DiCoW retry 651c6876" \
    -p Type=oneshot -p Restart=no -p TimeoutStartSec=infinity -p MemoryMax=3G -p MemoryHigh=2500M \
    -p MemorySwapMax=0 -p OOMPolicy=continue -p Nice=15 -p CPUWeight=10 -p CPUQuota=100% \
    -p IOWeight=10 -p IOSchedulingClass=idle -p RestrictAddressFamilies=AF_UNIX \
    --working-directory="$directory" --setenv=CUDA_VISIBLE_DEVICES= --setenv=OPENBLAS_NUM_THREADS=1 \
    --setenv=MKL_NUM_THREADS=1 --setenv=OMP_NUM_THREADS=1 --setenv=HF_HUB_OFFLINE=1 \
    "$python" -I -B "$directory/retry.py" monitor
