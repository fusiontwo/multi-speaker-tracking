#!/bin/bash
set -euo pipefail
for unit in dicow-direct-20261203 spatex-fixed4-enrolled-activity-gate3 spatex-native-standard-heldout-1203 phasecoder-bound-collapse-replay-1203 dixtral-original-plaza-raw-1203; do
    while systemctl --user --quiet is-active "$unit"; do sleep 30; done
done
exec env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/dicow-independent/bin/python -IB audit/completion-20261203/nemotron/first_chunk.py run
