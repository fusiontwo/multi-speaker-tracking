#!/usr/bin/env bash
set -euo pipefail
audit_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(cd -- "$audit_dir/../.." && pwd)
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run_cpu() {
    taskset -c 8,9 "$repo_dir/.artifacts/env/dixtral/bin/python" -B "$audit_dir/$1.py"
}
case "${1:-full}" in
    control) run_cpu control ;;
    full) run_cpu asr; run_cpu qa; run_cpu control ;;
    *) echo 'Usage: run.sh [full|control]' >&2; exit 2 ;;
esac
