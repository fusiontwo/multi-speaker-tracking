#!/bin/bash
set -euo pipefail
export TORIO_USE_FFMPEG_VERSION=5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PRA_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
d=audit/final-20261206
shopt -s nullglob
for ck in "$d"/spx-endpoints/*/*/*.pt; do
  rel=${ck#"$d/spx-endpoints/"}
  IFS=/ read -r arm stage file <<< "$rel"
  step=${file%.pt}
  [[ -e "$d/spx-dev/$arm/$stage/$step.json" ]] && continue
  taskset -c 10,11 .artifacts/env/spatex-train-gpu/bin/python -IB "$d/spx_panel.py" "$arm" "$stage" "$step"
  break
done
