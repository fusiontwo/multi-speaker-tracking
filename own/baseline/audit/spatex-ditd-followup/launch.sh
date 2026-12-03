#!/usr/bin/env bash
# Start or reattach the existing pair of user units. All artifacts live beside this script.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
if [[ -f SHA256SUMS ]]; then sha256sum --quiet -c SHA256SUMS && exit 0; fi
ensure_unit() {
    local unit=$1 entry=$2
    shift 2
    case "$(systemctl --user show "$unit" -p ActiveState --value)" in
        active|activating|reloading) return ;;
    esac
    systemd-run --user --unit="$unit" --working-directory="$PWD" --setenv=CUDA_VISIBLE_DEVICES= \
        --property=Restart=on-failure --property=RestartSec=60 "$@" /bin/bash "$entry"
}
ensure_unit spatex-ditd-fullscene-cpu.service run.sh --property=Nice=10 --property=CPUQuota=400% \
    --property=MemoryHigh=6G --property=MemoryMax=8G --property=MemorySwapMax=0
ensure_unit spatex-ditd-fullscene-report.service finish.sh --property=Nice=15 \
    --property=CPUQuota=50% --property=MemoryMax=512M --property=MemorySwapMax=0
