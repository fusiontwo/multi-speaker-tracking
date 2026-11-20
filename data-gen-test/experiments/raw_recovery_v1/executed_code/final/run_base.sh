#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "$0")/.." && pwd)"
prior_root="$task_root/../motivation_exp"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export LD_LIBRARY_PATH="$prior_root/.venv/lib/python3.10/site-packages/nvidia/cublas/lib:/home/yereum/miniconda3/envs/spatialnet/lib/python3.10/site-packages/nvidia/cudnn/lib:/home/yereum/miniconda3/envs/spatialnet/lib/python3.10/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$prior_root/.venv/bin/python" -u "$task_root/research_recovery/$1" "${@:2}"
