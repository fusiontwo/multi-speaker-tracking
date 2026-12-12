#!/bin/bash
set -euo pipefail
r=audit/completion-20261203
while [[ ! -s "$r/spatex/scores.json" ]] || ! [[ -s "$r/gemma/g2.json" ]]; do sleep 20; done
exec flock "$r/large-cpu-training.lock" env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral-gpu/bin/python -IB "$r/gemma/pilot.py"
