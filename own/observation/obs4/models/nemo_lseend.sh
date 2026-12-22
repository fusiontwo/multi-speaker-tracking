#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" XDG_CACHE_HOME=$PWD/.cache/nemo
export MPLCONFIGDIR=$XDG_CACHE_HOME/mpl NUMBA_CACHE_DIR=$XDG_CACHE_HOME/numba TMPDIR=$XDG_CACHE_HOME
mkdir -p "$TMPDIR"
export PYTHONPATH="$PWD/../../baseline/.artifacts/src/lseend/LS-EEND"
exec ../../baseline/.artifacts/env/lseend-independent/bin/python -u models/nemo_lseend.py "$@"
