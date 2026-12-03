#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d"
sha256sum --quiet -c frozen.sha256
unit=spatex-fixed4-cuda-resume-audit.service
if systemctl --user is-active --quiet "$unit"; then
    cat status.json
    exit 0
fi
attempt=$(mktemp -d "$d/gpu-XXXXXXXX")
exec systemd-run --user --unit="$unit" --collect --description='Bounded fixed-4 CUDA AMP checkpoint verification' \
    -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p Nice=10 -p KillMode=control-group \
    -p "WorkingDirectory=$d" -p "ExecStopPost=/usr/bin/python3 -B $d/service.py stop ${attempt##*/}" \
    /usr/bin/taskset -c 8,9 /usr/bin/python3 -B "$d/service.py" serve "${attempt##*/}"
