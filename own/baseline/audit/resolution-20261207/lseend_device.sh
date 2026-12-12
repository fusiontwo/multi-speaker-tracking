#!/bin/bash
set -eu
name=baseline-dec05-lseenddev
systemd-run --user --collect --unit="$name" --working-directory="$PWD" \
    --setenv=BASELINE_WORKER_UNIT="$name" --setenv=BASELINE_SINGLE_WINDOW=1 \
    -p Type=exec -p KillMode=control-group -p TimeoutStopSec=10 -p RuntimeMaxSec=1200 \
    -p OOMPolicy=stop -p MemoryMax=4G -p MemoryHigh=4G -p MemorySwapMax=0 \
    -p CPUAffinity=9 -p CPUQuota=100% -p Nice=15 -p IOWeight=10 -p UMask=0077 \
    /usr/bin/python3 -IB audit/completion-20261203/resources/bounded.py lseenddev \
    --high 4 --limit 8 --existing-unit-limit 4 --stop 7 --start-ram 36 --floor 24 --gpu -- \
    env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 /usr/bin/python3 -IB audit/resolution-20261207/lseend_device_recover.py
