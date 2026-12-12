#!/usr/bin/env bash
# LS-EEND residual-gap diagnostic D2 (pipe control), S = 5, installation A; one process at a time.
# Restart of D2 after the coordinator's RAM limit at 10:18 (<= 2 concurrent LS-EEND processes, <= 8 GB RSS): the first D2
# processes were stopped at 10:19 (partial dirs kept as D2-pipe-control/aborted-1019-run-*-S5). Waits until the two D1 runs
# have ended, then runs D2 test and dev sequentially.
# Run: setsid nohup bash recipes/lseend_gap_20261202_d2.sh > .artifacts/outputs/lseend-gap-20261202/logs/driver-d2.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
OUT=.artifacts/outputs/lseend-gap-20261202
PY=.artifacts/env/lseend/bin/python
RUNNER=recipes/lseend_paperfaithful_20261202.py
TREE=.artifacts/src/lseend/LS-EEND
OVERLAY=.artifacts/env/lseend-lightning-overlay
mem_ok() { [ "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" -gt $((16 * 1024 * 1024)) ]; }
disk_ok() { [ "$(df --output=avail -k / | tail -1)" -gt $((20 * 1024 * 1024)) ]; }
while pgrep -f "lseend-gap-20261202/D1-sox1441/run-" > /dev/null; do sleep 20; done
echo "$(date +%T) D1 processes ended"
fail=0
for split in test dev; do
  until mem_ok; do echo "$(date +%T) waiting for MemAvailable > 16 GiB (D2 $split)"; sleep 30; done
  disk_ok || { echo "$(date +%T) disk below 20 GB free, not starting D2 $split"; fail=$((fail + 1)); continue; }
  echo "$(date +%T) start D2-pipe-control $split"
  nice -n 10 taskset -c 12-15 $PY -I -B $RUNNER infer --data $OUT/D2-pipe-control/data-$split --bound 5 \
    --run $OUT/D2-pipe-control/run-$split-S5 --tree $TREE --overlay $OVERLAY > $OUT/logs/D2-pipe-control-$split.log 2>&1 \
    || fail=$((fail + 1))
  echo "$(date +%T) end D2-pipe-control $split"
done
echo "$(date +%T) done, failed jobs: $fail"
