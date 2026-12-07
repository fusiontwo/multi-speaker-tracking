#!/bin/bash
set -euo pipefail
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
d=audit/resolution-20261207
folder=nemo-full
if [[ ${1:-} == stable ]]; then
  export NEMO_FULL_STABLE_KERNELS=1
  folder=nemo-stable-full
fi
for side in A B; do
  stack=cu13
  if [[ $side == B ]]; then stack=cu12; fi
  py=.artifacts/env/nemotron-official-$stack/bin/python
  if [[ ! -s "$d/$folder/$side/score.json" ]]; then
    "$py" -IB "$d/nemo_observe_checkpoints.py" "$side"
    "$py" -IB recipes/nemo_score.py "$d/$folder/$side"
  fi
done
