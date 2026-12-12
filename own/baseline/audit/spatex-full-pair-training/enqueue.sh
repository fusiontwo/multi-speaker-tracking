#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d"
exec 9>.submit.lock
flock 9
if [[ -e submitted ]]; then
    cat submitted
    [[ ! -f status.json ]] || cat status.json
    exit 0
fi
sha256sum --quiet -c frozen.sha256
job=$(mktemp -d "$d/run-XXXXXXXX")
unit=spatex-fixed4-full-pair-training.service
systemd-run --user --unit="$unit" --collect --description='Fixed-budget two-second paired vs standard SPATEX supervision' \
    -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p CPUWeight=20 -p Nice=10 \
    -p KillMode=control-group -p "WorkingDirectory=$d" \
    -p "ExecStopPost=/usr/bin/python3 -B $d/service.py stop ${job##*/}" \
    /usr/bin/taskset -c 8,9 /usr/bin/python3 -B "$d/service.py" serve "${job##*/}"
printf '%s %s\n' "$unit" "${job##*/}" > .submitted.pending
mv .submitted.pending submitted
