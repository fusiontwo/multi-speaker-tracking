#!/bin/bash
set -euo pipefail
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORIO_USE_FFMPEG_VERSION=5
root=audit/completion-20261203/spatex/single
base=.artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision
for stop in 128 384 768 1280 1896; do
  for arm in single paired corrected; do
    [[ -s "$base/$arm/four/eval-$stop.json" ]] && continue
    taskset -c 4,5 .artifacts/env/spatex-train-gpu/bin/python -IB "$root/matched.py" "$arm" four "$stop"
  done
  if python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$base/single/four/eval-$stop.json"; then break; fi
done
