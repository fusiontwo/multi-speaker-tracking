#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${NEMO_GPU:-}" XDG_CACHE_HOME=$PWD/.cache/nemo
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl NUMBA_CACHE_DIR=$XDG_CACHE_HOME/numba TMPDIR=$XDG_CACHE_HOME
mkdir -p "$TMPDIR"
export PYTHONPATH=$PWD:$PWD/../../baseline/models/nemotron/source
exec ../../baseline/.artifacts/env/nemotron-official-cu13/bin/python -P -u "$@"
