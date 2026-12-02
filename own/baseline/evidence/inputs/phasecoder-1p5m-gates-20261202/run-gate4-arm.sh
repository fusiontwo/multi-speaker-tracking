#!/usr/bin/env bash
# usage: run-gate4-arm.sh <name> '<json config>'   (both GPU locks, one hold, nvidia-smi logged at start)
cd /home/yereum/proj/multi-speaker/own/baseline
echo "wait $1 $(date -Is)"
flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock bash -c "echo lease $1 \$(date -Is); nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' nice -n 10 taskset -c 0-7 .artifacts/env/phasecoder-gpu/bin/python -I -B recipes/phasecoder_1p5m_gates_20261202.py gate4 $1 '$2'"
echo "exit=$? $1 $(date -Is)"
