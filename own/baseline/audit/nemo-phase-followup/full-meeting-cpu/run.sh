#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
exec systemd-run --user --unit=nemo-ts3003c-full-cpu --collect --expand-environment=no \
  -p RuntimeMaxSec=13h -p MemoryMax=6G -p MemorySwapMax=0 -p Nice=15 -p CPUQuota=200% \
  /usr/bin/taskset -c 14,15 /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  PYANNOTE_METRICS_ENABLED=0 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false TQDM_DISABLE=1 \
  /usr/bin/python3 -IBu "$here/manage.py"
