#!/bin/bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GEMMA_FOLLOWUP_AUDIO_STAGE=1
r=audit/completion-20261203/gemma
d=audit/followup-20261205
bash audit/run-20261205/g4.sh
python3 -IB "$d/gemma_metrics.py"
if [[ -s "$r/counterfactual-result.json" && ! -s "$d/gemma-train-pairs/result.json" ]]; then
  flock -n .artifacts/large-gpu.lock flock -n .artifacts/dicow-second-gpu.lock taskset -c 6,7 env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TORIO_USE_FFMPEG_VERSION=5 TOKENIZERS_PARALLELISM=false .artifacts/env/dixtral-gpu/bin/python -IB "$d/gemma_train_pairs.py"
fi
