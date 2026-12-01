#!/usr/bin/env bash
# SPATEX Strict attempt 2026-12-01: memory guard for this attempt's own jobs only. Every 5 s it reads MemAvailable; below
# 20 GiB it writes MEMSTOP and sends SIGTERM to every process group listed in <out>/pids/*.pgid (jobs started by the
# attempt's launcher with setsid). It never touches other processes. Ends when <out>/memguard.stop exists.
#   setsid nohup bash recipes/spatex_strict_20261201_memguard.sh >> <out>/logs/memguard.log 2>&1 < /dev/null &
set -uo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
out=$(readlink -f "$base/.artifacts")/outputs/spatex-strict-20261201
limit_kib=$((20 * 1024 * 1024))
mkdir -p "$out/pids"
echo "== $(date '+%F %T') memguard start, limit ${limit_kib} KiB"
low=0
while [ ! -e "$out/memguard.stop" ]; do
    avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    if [ "$avail" -lt "$low" ] || [ "$low" -eq 0 ]; then low=$avail; echo "== $(date '+%F %T') lowest MemAvailable so far ${low} KiB"; fi
    if [ "$avail" -lt "$limit_kib" ]; then
        echo "== $(date '+%F %T') MemAvailable ${avail} KiB < 20 GiB: stopping the attempt's jobs" | tee -a "$out/MEMSTOP"
        for f in "$out"/pids/*.pgid; do
            [ -e "$f" ] || continue
            pg=$(cat "$f"); kill -TERM -- "-$pg" 2>/dev/null && echo "   SIGTERM process group $pg ($f)" | tee -a "$out/MEMSTOP"
        done
        exit 1
    fi
    sleep 5
done
echo "== $(date '+%F %T') memguard end (lowest MemAvailable ${low} KiB)"
