#!/bin/bash
# PLLM spatial controls (registered 2026-12-02 18:58): three GPU holds, each under BOTH leases (large-gpu then dicow-second),
# <= 30 min each; nvidia-smi compute apps logged before each hold.
O=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
hold() {
  free=$(df --output=avail -B1 / | tail -1); if [ "$free" -lt 8000000000 ]; then echo "$(date -Iseconds) STOP: disk free $free < 8 GB"; exit 1; fi
  echo "$(date -Iseconds) compute apps before hold: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"
  echo "$(date -Iseconds) waiting for both leases: $1"
  flock large-gpu.lock flock dicow-second-gpu.lock timeout 1800 bash -c "echo \$(date -Iseconds) both leases acquired; $2; echo \$(date -Iseconds) hold end exit=\$?"
}
hold "rotate90 embeddings" "XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_PYTHON_CLIENT_PREALLOCATE=false taskset -c 8-11 nice -n 10 env/phasecoder-gpu/bin/python -I -B $O/scripts/pllm_rotate_embed.py embed"
hold "controls synthetic" "cd $O/scripts && taskset -c 8-11 nice -n 10 ../../../env/dixtral-gpu/bin/python -I -B pllm_controls.py --split test --conds sft,zero,shuffle,rotate90"
hold "controls RSL" "cd $O/scripts && taskset -c 8-11 nice -n 10 ../../../env/dixtral-gpu/bin/python -I -B pllm_controls.py --split rsl --conds sft,zero,shuffle,rotate90"
echo "$(date -Iseconds) controls driver end"
