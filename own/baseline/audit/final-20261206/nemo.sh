#!/bin/bash
set -eu
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export TMPDIR=/dev/shm HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
for side in A B; do
  [[ -s "audit/final-20261206/nemo/$side/trace.json" ]] && continue
  stack=cu13
  [[ $side == A ]] || stack=cu12
  taskset -c 4-6 ".artifacts/env/nemotron-official-$stack/bin/python" -IB audit/final-20261206/nemo.py "$side"
done
d=audit/final-20261206
[[ -s "$d/nemo/comparison.json" ]] || .artifacts/env/nemotron-official-cu13/bin/python -IB "$d/nemo_compare.py"
for side in A B; do
  [[ -s "$d/nemo/$side/numeric-target.json" && ! -s "$d/nemo/$side/numeric/trace.json" ]] || continue
  stack=cu13
  [[ $side == A ]] || stack=cu12
  export NEMO_NUMERIC_TARGET
  NEMO_NUMERIC_TARGET=$(cat "$d/nemo/$side/numeric-target.json")
  taskset -c 4-6 ".artifacts/env/nemotron-official-$stack/bin/python" -IB "$d/nemo.py" "$side"
done
[[ -s "$d/nemo/comparison.json" ]] || .artifacts/env/nemotron-official-cu13/bin/python -IB "$d/nemo_compare.py"

unset NEMO_NUMERIC_TARGET
for mode in first all; do
  [[ -s "$d/nemo/intervention/$mode/outcome.json" ]] && continue
  if [[ "$mode" == all ]] && python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["compared_to_archived_first_posterior"]["B"]["matching_recordings"]!=16)' "$d/nemo/intervention/first/outcome.json"; then break; fi
  taskset -c 4-6 env NEMO_CHUNK_INTERVENTION="$mode" .artifacts/env/nemotron-official-cu13/bin/python -IB "$d/nemo.py" A
done

.artifacts/env/nemotron-official-cu13/bin/python -IB "$d/nemo_linear.py"
for side in A B; do
  [[ -s "$d/nemo/linear/$side/trace.json" ]] && continue
  stack=cu13
  [[ $side == A ]] || stack=cu12
  taskset -c 4-6 env NEMO_LINEAR_CONTROL=1 ".artifacts/env/nemotron-official-$stack/bin/python" -IB "$d/nemo.py" "$side"
done
.artifacts/env/nemotron-official-cu13/bin/python -IB "$d/nemo_linear.py"
