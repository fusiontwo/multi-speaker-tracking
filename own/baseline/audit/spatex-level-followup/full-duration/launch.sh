#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$d/../../.." && pwd)
test "$PWD" = "$root"
unit=spatex-fixed4-level-full-duration
if systemctl --user is-active --quiet "$unit.service"; then
    systemctl --user show "$unit.service" -p MainPID -p ActiveState
    exit 0
fi
(cd "$d/.." && sha256sum -c evidence.sha256 && sha256sum -c frozen.sha256)
(cd "$d" && sha256sum -c frozen.sha256)
systemd-run --user --unit="$unit" --collect --description='Whole-waveform fixed-4 relative level trial on 16 held-out scenes' \
    -p WorkingDirectory="$root" -p CPUQuota=200% -p Nice=10 -p CPUWeight=20 -p MemoryMax=4608M -p MemorySwapMax=0 \
    --setenv=CUDA_VISIBLE_DEVICES= --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
    --setenv=OMP_NUM_THREADS=2 --setenv=MKL_NUM_THREADS=2 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=PRA_NUM_THREADS=2 \
    --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=TORIO_USE_FFMPEG_VERSION=5 \
    taskset -c 8,9 bash "$d/worker.sh"
