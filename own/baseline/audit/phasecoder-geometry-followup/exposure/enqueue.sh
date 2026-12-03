#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
unit=phasecoder-rotation-exposure-successor.service
if systemctl --user is-active --quiet "$unit"; then exit 0; fi
if systemd-run --user --collect --unit="$unit" --service-type=exec \
    --description='PhaseCoder §4.3 bounded K8/K16 diagnostic after DiCoW P0' \
    -p RuntimeMaxSec=infinity -p CPUAffinity=4-7 -p MemoryMax=8G -p MemorySwapMax=0 \
    -p Nice=10 -p CPUWeight=20 -p IOWeight=20 --working-directory="$here" \
    /usr/bin/python3 -IB "$here/queue_job.py" serve; then exit 0; fi
systemctl --user is-active --quiet "$unit"
