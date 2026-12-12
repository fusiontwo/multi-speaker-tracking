#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python=../../.artifacts/env/spatex/bin/python
if [[ ${1:-} == worker ]]; then
    parity=$2
    shift 2
    for subset in "$@"; do "$python" -IBu score.py "$subset" "$parity"; done
    exit
fi
exec 9>worker.lock
flock -w 5 9 || { echo 'The full-scene job already holds the lock'; exit 1; }
taskset -c 2,3 "$python" -IBu reuse.py
taskset -c 2,3 bash run.sh worker 0 1_4ch_fixed 9ch_unmatch 10ch_unmatch &
first=$!
taskset -c 4,5 bash run.sh worker 1 10ch_unmatch 9ch_unmatch 1_4ch_fixed &
second=$!
status=0
wait "$first" || status=$?
wait "$second" || status=$?
exit "$status"
