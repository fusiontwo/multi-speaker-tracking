#!/bin/bash
set -euo pipefail
r=audit/completion-20261203
while [[ ! -s "$r/spatex/paired/dev-31.json" ]]; do
    state=$(systemctl --user show spatex-cpu-checkpointed-controls-1203 --property=ActiveState --value)
    case "$state" in active|activating|reloading) sleep 30;; *) break;; esac
done
while [[ $(df -B1 --output=avail . | tail -1) -lt 42536870912 ]]; do sleep 30; done
exec flock "$r/large-cpu-training.lock" taskset -c 6,7 env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral-gpu/bin/python -IB "$r/gemma/g3_eval.py" --held-stage
