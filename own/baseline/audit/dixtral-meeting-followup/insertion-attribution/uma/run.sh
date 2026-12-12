#!/bin/bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$out/../../../.." && pwd)
cd "$out"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$out/tmp" HF_HOME="$out/tmp/hf" HF_MODULES_CACHE="$out/tmp/modules" XDG_CACHE_HOME="$out/tmp/cache" MPLCONFIGDIR="$out/tmp/mpl" TORCH_HOME="$out/tmp/torch"
mkdir -p "$TMPDIR"
exec "$base/.artifacts/env/dixtral/bin/python" -IB "$out/infer.py" > "$out/oracle.log" 2>&1
