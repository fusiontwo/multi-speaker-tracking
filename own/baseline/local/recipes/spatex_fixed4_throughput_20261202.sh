#!/usr/bin/env bash
# Throughput probe for the registered SPATEX fixed-4 retraining (PROTOCOL.md 2026-12-02 02:17): one epoch of 1,600 training items
# (200 steps of batch 8) + 80 validation items, official train.py, the prepared config with epochs 0 (= one epoch label);
# under both GPU leases. Output: wall time per step. Not a training result.
# Env: env/spatex-train-gpu = env/spatex-gpu package set (torch 2.8.0+cu128) + pyroomacoustics 0.9.0 (requirements.txt pin; the
# evaluation envs A/B lack it and stay untouched).
set -uo pipefail
R=/home/yereum/speech-official-XyMSS1
E=$R/outputs/spatex-fixed4-retrain-20261202/throughput
cd $R/src/spatex
export PYTHONDONTWRITEBYTECODE=1 TORIO_USE_FFMPEG_VERSION=5
start=$(date +%s.%N)
flock $R/large-gpu.lock flock $R/dicow-second-gpu.lock bash -c "echo leases \$(date +%T); s=\$(date +%s.%N); PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 $R/env/spatex-train-gpu/bin/python -m src.training.train $E --use_cuda --gpu_ids 0 --n_train_items 1600 --n_test_items 80; echo exit \$? wall \$(echo \"\$(date +%s.%N) - \$s\" | bc)"
