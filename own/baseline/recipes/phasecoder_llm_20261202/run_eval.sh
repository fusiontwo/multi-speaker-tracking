#!/bin/bash
# PLLM evaluation: each (condition, split) is one L-lease step (<= 11 GiB). Usage: run_eval.sh baseline:test sft:test ...
O=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
for job in "$@"; do
  cond=${job%%:*}; split=${job##*:}
  free=$(df --output=avail -B1 / | tail -1); if [ "$free" -lt 20500000000 ]; then echo "$(date -Iseconds) STOP: disk free $free"; break; fi
  echo "$(date -Iseconds) eval $cond $split: waiting for L lease"
  flock large-gpu.lock bash -c "echo \$(date -Iseconds) L lease acquired; cd $O/scripts && taskset -c 8-11 nice -n 10 ../../../env/dixtral-gpu/bin/python -I -B pllm_eval.py --condition $cond --split $split; echo \$(date -Iseconds) eval $cond $split exit=\$?"
done
