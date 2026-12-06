#!/bin/bash
set -euo pipefail
r=audit/completion-20261203
t="$r/gemma/t2-learning"
while [[ ! -s "$t/upstream.json" ]]; do
    systemctl --user --quiet is-active phasecoder-gemma-t2-pair-render-1203 || exit 1
    sleep 20
done
python3 -IB - "$t/upstream.json" <<'PY' || exit 0
import sys,json
sys.exit(int(not json.load(open(sys.argv[1]))['admitted']))
PY
exec 8>"$r/large-cpu-training.lock"
flock 8
while ! awk '/MemAvailable/{exit !($2>=23*1024*1024)}' /proc/meminfo || (( $(df -B1 --output=avail . | tail -1)<43073741824 )); do sleep 20; done
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TORIO_USE_FFMPEG_VERSION=5 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec timeout 10800 taskset -c 6,7 /usr/bin/python3 -B "$r/spatex/host_guard.py" .artifacts/env/dixtral-gpu/bin/python -IB "$t/learn.py"
