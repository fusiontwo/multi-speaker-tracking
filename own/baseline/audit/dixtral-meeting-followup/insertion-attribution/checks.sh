#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/source:$PWD/source/src"
py="$PWD/../../../.artifacts/env/dixtral-independent/bin/python"
for name in "$@"; do
 case "$name" in
 fix) "$py" check_fix.py ;;
 uma) "$py" uma/score.py ;;
 *) "$py" raw_score.py "$name" ;;
 esac
done
