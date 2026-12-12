#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=audit/completion-20261203/gemma/encoder-panel/measure.py
.artifacts/env/phasecoder-gpu/bin/python -IB "$p" export
.artifacts/env/dixtral-gpu/bin/python -IB "$p" measure
