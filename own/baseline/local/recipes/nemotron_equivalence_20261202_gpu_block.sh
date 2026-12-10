#!/usr/bin/env bash
# Nemotron NEM stream: the same steps as recipes/nemotron_equivalence_20261202_gpu.sh, but ONE EXCLUSIVE lease hold for the whole block
# (per-step release let a queued `flock -w` step of another stream in between every run). Inside the hold, each run starts only
# with MemAvailable >= 12 GiB and disk free >= 20 GB; one attempt per run. PROTOCOL.md amendment 2026-12-02 (NEM, lease grouping).
# Usage: bash recipes/nemotron_equivalence_20261202_gpu_block.sh STACK:CASE [STACK:CASE ...]
set -u
B=/home/yereum/proj/multi-speaker/own/baseline
R=/home/yereum/speech-official-XyMSS1
OUT=$R/outputs/nemotron-equivalence-20261202
LOG=$OUT/queue.log
mkdir -p $OUT
cd $B
echo "== $(date '+%F %T') block waiting for the EXCLUSIVE lease: $*" >> $LOG
flock $R/large-gpu.lock flock $R/dicow-second-gpu.lock nice -n 10 taskset -c 12-15 bash -c '
  B=/home/yereum/proj/multi-speaker/own/baseline; LOG=$1; shift
  echo "== $(date "+%F %T") block lease held: $*" >> $LOG
  for step in "$@"; do
    st=${step%%:*}; case=${step##*:}
    for mode in default patch; do
      a=$(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo)
      d=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
      if [ "$a" -lt 12 ] || [ "$d" -lt 20 ]; then echo "== $(date "+%F %T") STOP: MemAvailable ${a} GiB, disk ${d} GB" >> $LOG; exit 99; fi
      echo "== $(date "+%F %T") run $st $case $mode (MemAvailable ${a} GiB, disk ${d} GB, GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader))" >> $LOG
      python3 $B/tools/nemotron_equivalence_20261202.py run $st $case $mode >> $LOG 2>&1
      echo "== $(date "+%F %T") exit $?: $st $case $mode" >> $LOG
    done
  done
  echo "== $(date "+%F %T") block lease released" >> $LOG' block "$LOG" "$@"
