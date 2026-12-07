#!/bin/bash
set -eu
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export DICOW_MASK_SINGLETON_ONLY=1 DICOW_RESIDUAL_WINDOW=1 DICOW_RESPECT_FRAME_MASK=1 DICOW_FULL_DECODER=1 DICOW_LINEAR_PROBE=native
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for side in a b; do
  DICOW_REPLAY_INSTALLATION=$side .artifacts/env/dicow-independent/bin/python -IB audit/resolution-20261207/dicow_prefix.py
done
exec .artifacts/env/dicow-independent/bin/python -IB audit/resolution-20261207/dicow_mask_full_score.py
