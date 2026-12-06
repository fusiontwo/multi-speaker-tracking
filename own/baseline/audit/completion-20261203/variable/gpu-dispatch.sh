#!/bin/bash
set -euo pipefail
for unit in dicow-direct-20261203 spatex-fixed4-full-pair-training spatex-fixed4-enrolled-activity-gate3 spatex-native-standard-heldout-1203 phasecoder-bound-collapse-replay-1203 dixtral-original-plaza-raw-1203 nemotron-native-first-chunk-1203; do
    while systemctl --user --quiet is-active "$unit"; do sleep 30; done
done
while [[ $(df -B1 --output=avail . | tail -1) -lt 43300000000 ]] || ! awk '/MemAvailable/{exit !($2>=14*1024*1024)}' /proc/meminfo; do sleep 30; done
a=$(readlink -f .artifacts)
exec flock "$a/large-gpu.lock" flock "$a/dicow-second-gpu.lock" timeout 480 env TORIO_USE_FFMPEG_VERSION=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/spatex-gpu/bin/python -IB audit/completion-20261203/variable/gpu_factorial.py
