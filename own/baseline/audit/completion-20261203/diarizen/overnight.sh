#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYANNOTE_METRICS_ENABLED=0 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/audit/diarizen-v2-followup/full-meeting/tmp"
export XDG_CACHE_HOME="$PWD/audit/diarizen-v2-followup/full-meeting/cache" MPLCONFIGDIR="$PWD/audit/diarizen-v2-followup/full-meeting/cache/mpl"
exec /usr/bin/taskset -c 0-3 /usr/bin/python3 -IBu audit/completion-20261203/diarizen/overnight.py run
