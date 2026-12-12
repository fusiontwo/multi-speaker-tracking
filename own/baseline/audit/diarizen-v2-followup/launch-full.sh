#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
unit=diarizen-v2-aishell4-full-cpu
if systemctl --user is-active --quiet "$unit.service"; then
    systemctl --user show "$unit.service" -p ActiveState -p MainPID
    exit 0
fi
mkdir -p "$here/full-meeting/tmp" "$here/full-meeting/cache"
systemd-run --user --unit="$unit" --collect --description="Paired DiariZen v2 whole-meeting AISHELL-4 CPU evaluation" \
    --property=Restart=on-failure --property=RestartSec=90s --property=StartLimitIntervalSec=1h --property=StartLimitBurst=3 \
    --property=AllowedCPUs=0-3 --property=CPUQuota=400% --property=CPUWeight=25 --property=Nice=10 \
    --property=MemoryHigh=15G --property=MemoryMax=18G --property=MemorySwapMax=0 \
    --property=WorkingDirectory="$here" --setenv=CUDA_VISIBLE_DEVICES= --setenv=HF_HUB_OFFLINE=1 \
    --setenv=HF_DATASETS_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 --setenv=HF_HUB_DISABLE_TELEMETRY=1 \
    --setenv=PYANNOTE_METRICS_ENABLED=0 --setenv=WANDB_MODE=disabled --setenv=PYTHONDONTWRITEBYTECODE=1 \
    --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
    --setenv=NUMEXPR_NUM_THREADS=1 --setenv=TMPDIR="$here/full-meeting/tmp" \
    --setenv=XDG_CACHE_HOME="$here/full-meeting/cache" --setenv=MPLCONFIGDIR="$here/full-meeting/cache/mpl" \
    /usr/bin/python3 -IBu "$here/full_meeting.py" run
