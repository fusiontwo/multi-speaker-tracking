#!/bin/bash
set -euo pipefail
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export HYDRA_FULL_ERROR=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NEMO_DISPATCH_CHECK=fp64-gelu-fp32-reduction NEMO_CACHE_PREFIX=1
folder=nemo-linear-cache
if [[ "${1:-}" == conv ]]; then
  folder=nemo-conv-cache
  export NEMO_CACHE_CONV=1
fi
for side in A B; do
  stack=cu13
  if [[ $side == B ]]; then stack=cu12; fi
  if [[ ! -s "audit/resolution-20261207/$folder/$side/cache.json" ]]; then
    taskset -c 4-6 ".artifacts/env/nemotron-official-$stack/bin/python" -IB audit/final-20261206/nemo.py "$side"
  fi
done
.artifacts/env/nemotron-official-cu13/bin/python -IB audit/resolution-20261207/nemo_cache_precision.py "$folder"
.artifacts/env/nemotron-official-cu13/bin/python -IB audit/resolution-20261207/nemo_second_compare.py
