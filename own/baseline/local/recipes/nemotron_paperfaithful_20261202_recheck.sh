#!/usr/bin/env bash
# Nemotron paper-faithful track: the two cu13 feature-level checks re-run with patch v2 (PROTOCOL.md amendment of 2026-12-02).
# Each step waits for both leases on its own (flock large-gpu.lock flock dicow-second-gpu.lock nice -n 10), MemAvailable >= 12 GiB.
set -u
B=/home/yereum/proj/multi-speaker/own/baseline
R=/home/yereum/speech-official-XyMSS1
OUT=$R/outputs/nemotron-paperfaithful-20261202
LOG=$OUT/recheck.log
C=$B/tools/nemotron_lean_frontend_check.py
cd $B
say() { echo "== $(date '+%F %T') $*" >> $LOG; }
gpu() {
  say "waiting for the leases: $*"
  flock $R/large-gpu.lock flock $R/dicow-second-gpu.lock nice -n 10 bash -c '
    a=$(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo)
    if [ "$a" -lt 12 ]; then echo "MemAvailable ${a} GiB < 12 GiB: step not started"; exit 99; fi
    echo "leases held $(date "+%T"), MemAvailable ${a} GiB, GPU $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
    exec "$@"' gpu-step "$@" >> $LOG 2>&1
  local rc=$?
  say "exit $rc: $*"
  return $rc
}
say "recheck start (pid $$)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu python3 $C cu13 nsf-sc
gpu python3 $C cu13 sdm
say "recheck end"
