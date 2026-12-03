#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d"
exec 9>.submit.lock
flock 9
if [[ -f submitted ]]; then
    cat submitted status.json
    exit 0
fi
sha256sum --quiet -c SHA256SUMS
run=$(mktemp -d "$d/run-XXXXXXXX")
unit=spatex-fixed4-enrolled-activity-gate3.service
systemd-run --user --unit="$unit" --collect -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p CPUWeight=10 -p Nice=12 \
    -p KillMode=control-group -p "WorkingDirectory=$d" -p "ExecStopPost=/usr/bin/python3 -B $d/queue_job.py stop ${run##*/}" \
    /usr/bin/taskset -c 0,1 /usr/bin/python3 -B "$d/queue_job.py" serve "${run##*/}"
printf '%s %s\n' "$unit" "${run##*/}" > .submitted.pending
mv .submitted.pending submitted
