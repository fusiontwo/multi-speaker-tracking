#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
r=audit/run-20261205
src=audit/completion-20261203
case "$1" in
c1) set -- c1 15 18 16.5 46 36 28800 cpu bash "$r/c1.sh";;
c2) set -- c2 4 6 5.4 40 36 28800 cpu taskset -c 8,9 env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 "PYTHONPATH=$PWD/.artifacts/src/community-benchmark-20250814/src" .artifacts/env/community/bin/python -B "$src/community/august_full.py";;
c2score) set -- c2score 1 2 1.6 36 36 1800 cpu taskset -c 8 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/community-first-score-metrics/bin/python -IB "$src/community/august_score.py";;
g1) set -- g1 9 12 10 36 24 1200 gpu flock -n .artifacts/large-gpu.lock flock -n .artifacts/dicow-second-gpu.lock /usr/bin/python3 -IB "$r/g1.py";;
g1score) set -- g1score 2 3 2.6 36 24 1200 cpu taskset -c 9 env OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/dicow-independent/bin/python -IB "$r/g1_score.py";;
g3) set -- g3 4 8 7 36 24 2400 gpu bash "$r/g3.sh";;
g4) set -- g4 19 25 22 36 28 7200 gpu bash "$r/g4.sh";;
g5) set -- g5 9 12 11.5 36 24 2400 gpu bash "$src/nemotron/dispatch.sh";;
g6) set -- g6 4 6 5.7 36 24 5400 gpu bash "$r/g6.sh";;
g7) set -- g7 7 11 9.8 36 24 28800 gpu bash "$src/spatex/single/matched.sh";;
esac
exec python3 -IB "$r/start_worker.py" "$@"
