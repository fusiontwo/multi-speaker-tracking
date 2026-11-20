#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec "$task_root/../motivation_exp/runs/20261105_adversarial/.venv/bin/python" -u "$task_root/research_recovery/diarize.py" "$@"
