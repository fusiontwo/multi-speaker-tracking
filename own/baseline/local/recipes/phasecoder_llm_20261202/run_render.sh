#!/bin/bash
# PLLM render + spatial-token extraction, one split per S-lease acquisition (lease released between splits).
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
bash /home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202/scripts/gpu_gate.sh
for split in "$@"; do
  echo "$(date -Iseconds) START render $split (waiting for S lease)"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_PYTHON_CLIENT_PREALLOCATE=false flock dicow-second-gpu.lock \
    taskset -c 8-11 nice -n 10 env/phasecoder-gpu/bin/python -I -B outputs/phasecoder-llm-20261202/scripts/pllm_render.py --split $split
  echo "$(date -Iseconds) END render $split exit=$?"
done
