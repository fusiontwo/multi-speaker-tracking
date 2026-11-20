#!/usr/bin/env bash
# Source from motivation_exp. Keep CPU thread count fixed for runtime comparisons.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.10/site-packages/nvidia/cublas/lib:/home/yereum/miniconda3/envs/spatialnet/lib/python3.10/site-packages/nvidia/cudnn/lib:/home/yereum/miniconda3/envs/spatialnet/lib/python3.10/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
