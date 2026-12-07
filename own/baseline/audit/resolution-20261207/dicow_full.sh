#!/bin/bash
set -eu
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export DICOW_FULL_DECODER=1 DICOW_LINEAR_PROBE="${1:-cross_and_linear}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.artifacts/env/dicow-independent/bin/python -IB audit/resolution-20261207/dicow_prefix.py
if [[ ${DICOW_RESPECT_FRAME_MASK:-0} == 1 ]]; then
  python3 -IB audit/resolution-20261207/dicow_mask_compare.py
elif [[ ${DICOW_RESIDUAL_WINDOW:-0} == 1 ]]; then
  python3 -IB audit/resolution-20261207/dicow_residual.py
else
  .artifacts/env/dicow-independent/bin/python -IB audit/resolution-20261207/dicow_full_check.py "$DICOW_LINEAR_PROBE"
fi
