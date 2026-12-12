#!/bin/bash
set -euo pipefail
while systemctl --user --quiet is-active spatex-single-source-population-1203; do sleep 30; done
exec env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .artifacts/env/spatex-gpu-b/bin/python -IB audit/completion-20261203/spatex/single/verify.py
