#!/usr/bin/env bash
# LS-EEND residual-gap diagnostics D1 (SoX 14.4.1 pipe) and D2 (pipe control), S = 5, installation A.
# Registration: PROTOCOL.md "Registered 2026-12-02 10:15 KST: LS-EEND residual-gap analysis".
# Run: setsid nohup bash recipes/lseend_gap_20261202.sh > .artifacts/outputs/lseend-gap-20261202/logs/driver.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
OUT=.artifacts/outputs/lseend-gap-20261202
PY=.artifacts/env/lseend/bin/python
RUNNER=recipes/lseend_paperfaithful_20261202.py
TREE=.artifacts/src/lseend/LS-EEND
OVERLAY=.artifacts/env/lseend-lightning-overlay
mem_ok() { [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -gt $((16 * 1024 * 1024)) ]; }
disk_ok() { [ "$(df --output=avail -k / | tail -1)" -gt $((20 * 1024 * 1024)) ]; }
pids=()
for job in D1-sox1441:test D1-sox1441:dev D2-pipe-control:test D2-pipe-control:dev; do
  name=${job%%:*}; split=${job##*:}
  until mem_ok; do echo "$(date +%T) waiting for MemAvailable > 16 GiB ($name $split)"; sleep 30; done
  disk_ok || { echo "$(date +%T) disk below 20 GB free, not starting $name $split"; continue; }
  echo "$(date +%T) start $name $split"
  nice -n 10 taskset -c 12-15 $PY -I -B $RUNNER infer --data $OUT/$name/data-$split --bound 5 \
    --run $OUT/$name/run-$split-S5 --tree $TREE --overlay $OVERLAY > $OUT/logs/$name-$split.log 2>&1 &
  pids+=($!)
  sleep 20
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "$(date +%T) done, failed jobs: $fail"
