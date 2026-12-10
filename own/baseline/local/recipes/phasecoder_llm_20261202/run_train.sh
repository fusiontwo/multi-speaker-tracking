#!/bin/bash
# PLLM training driver (SUBSTITUTE LLM, reduced-scale retrain): segments of <= 55 min under the L lease (<= 11 GiB);
# the lease is released between segments; resumes from ckpt/resume.pt until plan.json is complete.
O=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
while [ ! -f $O/data/render-train.json ] || [ ! -f $O/data/render-val.json ]; do sleep 20; done   # GPU spatial tokens ready
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
for seg in $(seq 1 12); do
  if grep -q training_complete $O/logs/train.jsonl 2>/dev/null; then echo "$(date -Iseconds) training complete"; break; fi
  free=$(df --output=avail -B1 / | tail -1); if [ "$free" -lt 20500000000 ]; then echo "$(date -Iseconds) STOP: disk free $free"; break; fi
  echo "$(date -Iseconds) segment $seg: waiting for L lease"
  flock large-gpu.lock bash -c "echo \$(date -Iseconds) L lease acquired; cd $O/scripts && taskset -c 8-11 nice -n 10 ../../../env/dixtral-gpu/bin/python -I -B pllm_train.py --max-minutes 55; echo \$(date -Iseconds) segment exit=\$?"
  sleep 20
done
echo "$(date -Iseconds) driver end"
