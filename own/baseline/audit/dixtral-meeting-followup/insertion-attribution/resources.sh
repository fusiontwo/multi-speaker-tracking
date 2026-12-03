#!/bin/bash
set -u
cd "$(dirname "$0")"
unit="$1"
dest="$2"
while [[ $(systemctl --user show "$unit" -p SubState --value 2>/dev/null) == running ]]; do
    pid=$(systemctl --user show "$unit" -p MainPID --value)
    date -Is
    systemctl --user show "$unit" -p CPUUsageNSec -p MemoryPeak -p MemoryCurrent
    awk '/VmHWM:|Cpus_allowed_list:/{print}' "/proc/$pid/status" 2>/dev/null
    sleep 12
done >> "$dest"
systemctl --user show "$unit" -p ActiveState -p SubState -p ExecMainStatus -p Result -p CPUQuotaPerSecUSec -p RuntimeMaxUSec -p MemoryMax -p MemorySwapMax -p CPUUsageNSec -p MemoryPeak -p ExecMainStartTimestamp -p ExecMainExitTimestamp >> "$dest"
