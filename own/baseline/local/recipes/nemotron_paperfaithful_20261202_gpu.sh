#!/usr/bin/env bash
# Nemotron paper-faithful track, GPU queue (PROTOCOL.md "Registered 2026-12-02 ...: Nemotron paper-faithful track").
# Every GPU step waits for both leases on its own: flock large-gpu.lock flock dicow-second-gpu.lock nice -n 10 <step>,
# and starts only if MemAvailable >= 12 GiB once the leases are held. One attempt per step; a failed step is recorded, not retried.
# Launch: setsid nohup bash recipes/nemotron_paperfaithful_20261202_gpu.sh > <OUT>/queue.stdout 2>&1 < /dev/null &
set -u
B=/home/yereum/proj/multi-speaker/own/baseline
R=/home/yereum/speech-official-XyMSS1
OUT=$R/outputs/nemotron-paperfaithful-20261202
LOG=$OUT/queue.log
T=$B/tools/nemotron_paperfaithful_20261202.py
C=$B/tools/nemotron_lean_frontend_check.py
mkdir -p $OUT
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
valid() {  # the feature-level check of STACK and CHANNEL passed (and the stack's NOTSOFAR-1 SC check, the official-card reference)
  python3 - "$OUT/check-$1-$2/evidence.json" "$OUT/check-$1-nsf-sc/evidence.json" <<'EOF'
import json, sys
ok = True
for p in sys.argv[1:]:
    try:
        ok &= json.load(open(p))['verdict']['patch_valid'] is True
    except Exception:
        ok = False
sys.exit(0 if ok else 1)
EOF
}
say "queue start (pid $$)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 1. feature-level checks that decide the 16 GB route: the official card path where it fits (NOTSOFAR-1 SC), then AMI SDM
gpu python3 $C cu13 nsf-sc
gpu python3 $C cu13 sdm
# 2. the free conditions never run in the official stacks
gpu python3 $T trackb cu12 ali-near 30.4
for lat in 30.4 1.04 0.64 0.32; do gpu python3 $T card-default cu13 nsf-mhm $lat; done
for lat in 30.4 1.04 0.64 0.32; do gpu python3 $T card-default cu12 nsf-mhm $lat; done
# 3. single-stream compute latency in installation B (A measured 2026-11-30 with the same script)
for lat in 30.4 1.04 0.64 0.32; do gpu python3 $T timing cu12 $lat; done
# 4. remaining feature-level checks
for ch in ihm ali-far ali-near; do gpu python3 $C cu13 $ch; done
for ch in nsf-sc sdm ihm ali-far ali-near; do gpu python3 $C cu12 $ch; done
# 5. the card's command end to end with the compatibility patch, where its check passed
for pair in cu13:sdm cu13:ali-far cu12:sdm cu12:ali-far cu13:ihm cu13:ali-near cu12:ihm cu12:ali-near; do
  st=${pair%%:*}; ch=${pair##*:}
  if valid $st $ch; then
    for lat in 30.4 1.04 0.64 0.32; do gpu python3 $T lean-e2e $st $ch $lat; done
  else
    say "lean-e2e $st $ch not run: its feature-level check did not pass"
  fi
done
say "queue end"
touch $OUT/QUEUE_DONE
