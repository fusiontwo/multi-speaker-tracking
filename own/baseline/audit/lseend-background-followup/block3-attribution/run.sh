#!/usr/bin/env bash
set -eu
d=$(cd -- "$(dirname -- "$0")" && pwd)
exec systemd-run --user --collect --unit=lseend-section5-attribution --working-directory="$d" \
  -p MemoryMax=4G -p MemorySwapMax=0 -p CPUQuota=100% -p Nice=12 -p IOWeight=10 \
  --setenv=CUDA_VISIBLE_DEVICES= --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=MKL_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 \
  --setenv=HF_HUB_OFFLINE=1 /usr/bin/taskset -c 9 /usr/bin/python3 -IB "$d/run.py" "$@"
