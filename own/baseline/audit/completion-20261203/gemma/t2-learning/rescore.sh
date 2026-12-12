#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/gemma/t2-learning
while [[ ! -s "$r/result.json" ]]; do
    systemctl --user --quiet is-active phasecoder-gemma-t2-learning-1203 || exit 1
    sleep 15
done
exec taskset -c 2 /usr/bin/env CUDA_VISIBLE_DEVICES= .artifacts/env/dixtral-gpu/bin/python -IB "$r/rescore.py"
