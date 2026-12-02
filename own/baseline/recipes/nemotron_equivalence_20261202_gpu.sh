#!/usr/bin/env bash
# Nemotron patch equivalence vs the unmodified default path (NEM), GPU queue. PROTOCOL.md "Registered 2026-12-02 ...: Nemotron patch
# equivalence vs unmodified default path (NEM)". One EXCLUSIVE lease hold per step:
#   flock large-gpu.lock flock dicow-second-gpu.lock nice -n 10 taskset -c 12-15 <step>
# A step starts only with MemAvailable >= 12 GiB and disk free >= 20 GB. One attempt per step; a failure is recorded, not retried.
# Usage: bash recipes/nemotron_equivalence_20261202_gpu.sh [STEP ...]   (STEP = STACK:CASE; default = the registered order)
set -u
B=/home/yereum/proj/multi-speaker/own/baseline
R=/home/yereum/speech-official-XyMSS1
OUT=$R/outputs/nemotron-equivalence-20261202
LOG=$OUT/queue.log
T=$B/tools/nemotron_equivalence_20261202.py
mkdir -p $OUT
cd $B
say() { echo "== $(date '+%F %T') $*" >> $LOG; }
gpu() {
  say "waiting for the EXCLUSIVE lease: $*"
  flock $R/large-gpu.lock flock $R/dicow-second-gpu.lock nice -n 10 taskset -c 12-15 bash -c '
    a=$(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo)
    d=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
    if [ "$a" -lt 12 ]; then echo "MemAvailable ${a} GiB < 12 GiB: step not started"; exit 99; fi
    if [ "$d" -lt 20 ]; then echo "disk free ${d} GB < 20 GB: step not started"; exit 98; fi
    echo "lease held $(date "+%T"), MemAvailable ${a} GiB, disk ${d} GB, GPU $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
    exec "$@"' gpu-step "$@" >> $LOG 2>&1
  local rc=$?
  say "exit $rc: $*"
  return $rc
}
STEPS=("$@")
if [ ${#STEPS[@]} -eq 0 ]; then
  STEPS=(cu13:ali-far-sub3-30.4 cu13:sdm-sub4-30.4 cu13:sdm-sub4-0.32 cu13:sdm-3000-30.4 cu13:nsf-sc-30.4 cu13:nsf-sc-1.04
         cu12:ali-far-sub3-30.4 cu12:sdm-sub4-30.4 cu12:sdm-sub4-0.32 cu12:sdm-3000-30.4 cu12:nsf-sc-30.4 cu12:nsf-sc-1.04)
fi
say "queue start (pid $$): ${STEPS[*]}"
for step in "${STEPS[@]}"; do
  st=${step%%:*}; case=${step##*:}
  gpu python3 $T run $st $case default
  gpu python3 $T run $st $case patch
done
say "queue end"
