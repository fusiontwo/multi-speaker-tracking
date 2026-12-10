#!/usr/bin/env bash
# Light resource sampler for the 2026-11-29 GPU queue (user "PRIORITY OVERRIDE" §1-2, §6 KPIs). Every 15 s, one CSV line:
# GPU utilization / memory utilization / VRAM used / SM and memory clock / temperature / power / clock-event reasons, PCIe
# rx/tx (MB/s, nvidia-smi dmon), host MemAvailable / MemFree / SwapFree (MiB), cumulative pswpin / pswpout / pgmajfault,
# 1-min load, root-disk free (GiB), the GPU compute PIDs, and new kernel lines about Xid / NVRM errors / OOM / panic.
# Read-only: it changes nothing. Output: .artifacts/logs/resource-sampler-<date>.csv (+ .kernel.log)
#   setsid nohup bash tools/resource_sampler.sh >/dev/null 2>&1 < /dev/null &
set -u
base=$(cd "$(dirname "$0")/.." && pwd -P)
r=$(readlink -f "$base/.artifacts")
out=$r/logs/resource-sampler-$(date +%Y%m%d).csv
klog=${out%.csv}.kernel.log
[ -s "$out" ] || echo "time,gpu_util,gpu_mem_util,vram_used_mib,sm_mhz,mem_mhz,temp_c,power_w,clock_event_reasons,pcie_rx_mbs,pcie_tx_mbs,mem_available_mib,mem_free_mib,swap_free_mib,pswpin,pswpout,pgmajfault,load1,disk_free_gib,gpu_pids" > "$out"
since=$(date '+%F %T')
while true; do
    g=$(timeout 10 nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active --format=csv,noheader,nounits | tr -d ' ')
    p=$(timeout 10 nvidia-smi dmon -s t -c 1 2>/dev/null | awk '!/^#/{print $2","$3; exit}')
    pids=$(timeout 10 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')
    m=$(awk '/^MemAvailable:/{a=$2}/^MemFree:/{f=$2}/^SwapFree:/{s=$2}END{printf "%d,%d,%d", a/1024, f/1024, s/1024}' /proc/meminfo)
    v=$(awk '/^pswpin /{i=$2}/^pswpout /{o=$2}/^pgmajfault /{j=$2}END{printf "%d,%d,%d", i, o, j}' /proc/vmstat)
    l=$(cut -d' ' -f1 /proc/loadavg)
    d=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
    echo "$(date '+%F %T'),$g,${p:-,},$m,$v,$l,$d,$pids" >> "$out"
    now=$(date '+%F %T')
    timeout 10 journalctl -k --since "$since" --until "$now" --no-pager -q 2>/dev/null | grep -iE 'xid|nvrm.*error|out of memory|oom-kill|panic|thermal' >> "$klog"
    since=$now
    sleep 15
done
