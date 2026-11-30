#!/usr/bin/env bash
# PHASE 5 item 5: Nemotron single-stream GPU timing (diagnostic; nothing scored). Waits for the queued SPATEX GPU job (registered
# order: SPATEX checks first), then holds both GPU leases for the four latencies (per-run timeouts sum to 860 s < 15 min), then
# writes NEMOTRON_GPU_DONE for the coordinator.
set -u
R=/home/yereum/speech-official-XyMSS1
A=/home/yereum/proj/multi-speaker/own/baseline/audit/nemotron-research-path-20261130
LOG=$A/out/gpu-timing.log
SPATEX_PID=${1:-}
say() { echo "== $(date '+%F %T') $*" >> "$LOG"; }
say "queued (waiting for SPATEX job pid ${SPATEX_PID:-none})"
if [ -n "$SPATEX_PID" ]; then while [ -e /proc/$SPATEX_PID ]; do sleep 20; done; fi
say "SPATEX job gone; marker SPATEX_GPU_DONE present: $([ -e $R/outputs/spatex-research-20261130/SPATEX_GPU_DONE ] && echo yes || echo no)"
flock $R/large-gpu.lock flock $R/dicow-second-gpu.lock bash -c '
  R='"$R"'; A='"$A"'; LOG='"$LOG"'
  say() { echo "== $(date "+%F %T") $*" >> "$LOG"; }
  say "leases held; GPU: $(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader)"
  for spec in 30.4:120 1.04:200 0.64:240 0.32:300; do
    lat=${spec%%:*}; lim=${spec##*:}
    avail=$(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo)
    if [ "$avail" -lt 20 ]; then say "MemAvailable ${avail} GiB < 20: stop"; break; fi
    say "start $lat (timeout ${lim}s, MemAvailable ${avail} GiB)"
    env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      timeout $lim nice -n 10 $R/env/nemotron-official-cu13/bin/python -I $A/scripts/single_stream_timing.py \
      $A/out/timing-$lat $lat IS1009a > $A/out/timing-$lat.log 2>&1
    say "end $lat exit $?"
  done
  say "releasing leases; GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
'
say "flock exit $?"
touch $R/outputs/spatex-research-20261130/NEMOTRON_GPU_DONE
say "NEMOTRON_GPU_DONE written"
