#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PRA_NUM_THREADS=1
exec timeout 600 taskset -c 8,9 .artifacts/env/phasecoder-gpu/bin/python -IB audit/completion-20261203/gemma/t2-learning/prepare.py
