#!/bin/bash
# PLLM RSL transcripts (CPU only, no GPU lease): DiCoW v3.3 on the 360 pool recordings, then phase C (matching, final specs).
O=/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202
cd /home/yereum/proj/multi-speaker/own/baseline/.artifacts || exit 1
echo "$(date -Iseconds) RSL ASR start"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= ASR_THREADS=3 taskset -c 8-11 nice -n 15 \
  env/dicow-independent/bin/python -I -B $O/scripts/rsl_asr.py $O/data/rsl-mono.npz $O/data/rsl-asr-dicow.json
echo "$(date -Iseconds) RSL ASR exit=$?"
taskset -c 8-11 nice -n 15 env/phasecoder-gpu/bin/python -I -B $O/scripts/pllm_rsl.py c
echo "$(date -Iseconds) RSL phase C exit=$?"
