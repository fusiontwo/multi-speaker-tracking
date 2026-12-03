#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in release comparison; do
    envname=diarizen-official-torch211
    if [[ $s == comparison ]]; then envname=diarizen-gpu; fi
    taskset -c 10-11 ".artifacts/env/$envname/bin/python" -IB audit/diarizen-v2-followup/batch32.py "$s"
done
