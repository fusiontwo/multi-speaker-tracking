#!/usr/bin/env bash
export ASL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ASL_ROOT:$ASL_ROOT/vendor/notsofar${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export MPLBACKEND=Agg
export LD_LIBRARY_PATH="/home/yereum/proj/multi-speaker/motivation_exp/.venv/lib/python3.10/site-packages/nvidia/cublas/lib:/home/yereum/miniconda3/envs/spatialnet/lib/python3.10/site-packages/nvidia/cudnn/lib:/home/yereum/miniconda3/envs/spatialnet/lib/python3.10/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
