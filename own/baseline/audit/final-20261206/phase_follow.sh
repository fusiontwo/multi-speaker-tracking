#!/bin/bash
set -euo pipefail
d=audit/final-20261206
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB "$d/phase.py" --rehearsal

exec taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB "$d/phase_deform.py"
