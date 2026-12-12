#!/bin/bash
# PLLM smoke checks under the L lease (<= 11 GiB): shapes / merge check, then 3 optimizer steps of training for timing.
O=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
bash $O/scripts/gpu_gate.sh
while [ ! -f $O/data/render-val.json ]; do sleep 20; done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
echo "$(date -Iseconds) waiting for L lease"
flock large-gpu.lock bash -c "
  echo \$(date -Iseconds) L lease acquired
  cd $O/scripts && taskset -c 8-11 nice -n 10 ../../../env/dixtral-gpu/bin/python -I -B pllm_smoke.py
  echo \$(date -Iseconds) smoke exit=\$?
  cd $O/scripts && taskset -c 8-11 nice -n 10 ../../../env/dixtral-gpu/bin/python -I -B pllm_train.py --smoke-steps 3
  echo \$(date -Iseconds) train-smoke exit=\$?
"
