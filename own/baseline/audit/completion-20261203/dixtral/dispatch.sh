#!/bin/bash
set -euo pipefail
# The original GPU batch is instrumented only after all higher-priority registered GPU jobs release their leases.
for unit in dicow-direct-20261203 spatex-fixed4-full-pair-training spatex-fixed4-enrolled-activity-gate3 spatex-native-standard-heldout-1203 phasecoder-bound-collapse-replay-1203; do
    while systemctl --user --quiet is-active "$unit"; do sleep 45; done
done
while ! awk '/MemAvailable/{exit !($2>16*1024*1024)}' /proc/meminfo; do sleep 30; done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.artifacts/env/dixtral/bin/python
d=audit/completion-20261203/dixtral
for cohort in nsf ami; do
    args=()
    if [[ "$cohort" == ami ]]; then args+=(--ami); fi
    "$py" -IB "$d/replay.py" run "${args[@]}"
    "$py" -IB "$d/align.py" "$cohort"
done
