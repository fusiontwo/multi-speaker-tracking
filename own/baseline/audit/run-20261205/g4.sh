#!/bin/bash
set -eu
r=audit/completion-20261203/gemma
exec 7<.artifacts/large-gpu.lock
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 7 && flock -n 8 || exit 75
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 TOKENIZERS_PARALLELISM=false
if [[ ! -s "$r/counterfactual-result.json" ]]; then
  if [[ ${GEMMA_FOLLOWUP_AUDIO_STAGE:-0} == 1 ]]; then
    CUDA_VISIBLE_DEVICES=0 taskset -c 6,7 .artifacts/env/dixtral-gpu/bin/python -IB audit/followup-20261205/gemma_audio_stage.py
  else
    CUDA_VISIBLE_DEVICES=0 taskset -c 6,7 .artifacts/env/dixtral-gpu/bin/python -IB "$r/counterfactual_train.py" cuda
  fi
fi
CUDA_VISIBLE_DEVICES= taskset -c 6,7 .artifacts/env/dixtral-gpu/bin/python -IB "$r/paired_g3_eval.py"
