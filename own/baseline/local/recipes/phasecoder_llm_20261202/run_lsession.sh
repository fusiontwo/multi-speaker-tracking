#!/bin/bash
# One L-lease session (cap 11 GiB, < 60 min): PLLM smoke checks (shapes, merge check, 3 training steps), then the train-split
# render (PhaseCoder spatial tokens, ~1.4 GiB) unless it already exists.
O=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
echo "$(date -Iseconds) waiting for L lease"
flock large-gpu.lock bash -c "
  echo \$(date -Iseconds) L lease acquired
  cd $O/scripts && taskset -c 8-11 nice -n 10 ../../../env/dixtral-gpu/bin/python -I -B pllm_smoke.py
  echo \$(date -Iseconds) smoke exit=\$?
  cd $O/scripts && taskset -c 8-11 nice -n 10 ../../../env/dixtral-gpu/bin/python -I -B pllm_train.py --smoke-steps 3
  echo \$(date -Iseconds) train-smoke exit=\$?
  if [ ! -f $O/data/render-train.json ]; then
    cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_PYTHON_CLIENT_PREALLOCATE=false taskset -c 8-11 nice -n 10 env/phasecoder-gpu/bin/python -I -B outputs/phasecoder-llm-20261202/scripts/pllm_render.py --split train >> $O/logs/render.log 2>&1
    echo \$(date -Iseconds) render train exit=\$?
  fi
  echo \$(date -Iseconds) releasing L lease
"
