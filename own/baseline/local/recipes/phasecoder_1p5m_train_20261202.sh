#!/usr/bin/env bash
# P15 PhaseCoder-1.5M INDEPENDENT RETRAIN (reduced scale): training driver. Each segment (<= 55 min of python, then the
# lease is released) runs under both GPU leases (XLA_PYTHON_CLIENT_MEM_FRACTION=0.16, <= 2.5 GiB). Resumable: re-run
# this script; it continues from the last checkpoint in .artifacts/outputs/phasecoder-1p5m-retrain-20261202/train/.
# The RIR ring generator (CPU) must be running: recipes/phasecoder_1p5m_retrain_20261202.py rirgen --workers 3.
set -u
cd /home/yereum/proj/multi-speaker/own/baseline
PY=.artifacts/env/phasecoder-gpu/bin/python
R=recipes/phasecoder_1p5m_retrain_20261202.py
CUTOFF=${P15_STAGE1_CUTOFF:-2026-12-02T17:15:00+09:00}
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.16
# 10:58: with Triton GEMM autotuning the first compile ran > 9 min on 2 cores; cuBLAS GEMMs, no autotuning, 5 cores (3-7)
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0"
fails=0
while true; do
  mem=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if ! python3 -B tools/training_disk_preflight.py .artifacts/outputs --data 900000000 \
      --checkpoints 350000000 --temporary 64000000 --reserve 20000000000 --capture-seconds 3300 \
      || [ "$mem" -lt 11534336 ]; then
    echo "GUARD before segment: see volume budget above, MemAvailable $mem kB; waiting $(date -Is)"; sleep 120; continue
  fi
  echo "== segment: waiting for exclusive GPU leases $(date -Is)"
  if [ ! -f .artifacts/outputs/phasecoder-1p5m-retrain-20261202/train/plan.json ]; then
    # first segment: benchmark, plan by the registered rule, then train - all under one hold of both leases
    flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock bash -c "nice -n 10 taskset -c 3-7 $PY -I -B $R bench && \
      $PY -I -B $R train --init --from-bench && \
      nice -n 10 taskset -c 3-7 $PY -I -B $R train --minutes 50 --stage1-cutoff '$CUTOFF'"
  else
    flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock nice -n 10 taskset -c 3-7 $PY -I -B $R train --minutes 55 --stage1-cutoff "$CUTOFF"
  fi
  rc=$?
  echo "== segment exit=$rc $(date -Is)"
  if [ $rc -eq 10 ]; then echo "TRAINING COMPLETE $(date -Is)"; break; fi
  if [ $rc -ne 0 ]; then
    fails=$((fails + 1))
    if [ $fails -ge 3 ]; then echo "STOP: 3 failed segments $(date -Is)"; exit 1; fi
  else
    fails=0
  fi
  sleep 45          # let queued jobs take the lease between segments
done
