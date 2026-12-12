#!/bin/bash
set -eu
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export DICOW_FORCE_WINDOW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for mode in native per_speaker cross_attention cross_and_linear; do
  DICOW_LINEAR_PROBE=$mode .artifacts/env/dicow-independent/bin/python -IB audit/resolution-20261207/dicow_prefix.py
done
