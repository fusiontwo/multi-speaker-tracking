#!/bin/bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
p="$d/../../../.artifacts/env/spatex-train-gpu/bin/python"
case "$1" in stages|gradients|levels|geometry_test|activity_test|intervene|verify) ;; *) exit 2;; esac
exec systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=0 -p CPUQuota=200% -p CPUWeight=10 \
    /usr/bin/timeout -k 5 720 /usr/bin/nice -n 12 /usr/bin/taskset -c 0,1 \
    /usr/bin/env CUDA_VISIBLE_DEVICES= "$p" -B "$d/$1.py"
