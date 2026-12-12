#!/bin/bash
set -euo pipefail
check=audit/completion-20261203/phasecoder/replay/admission.py
exec 8<.artifacts/large-gpu.lock
exec 9<.artifacts/dicow-second-gpu.lock
while true; do
    if python3 -IB "$check" && flock -n 8; then
        if flock -n 9; then
            if python3 -IB "$check"; then break; fi
            flock -u 9
        fi
        flock -u 8
    fi
    sleep 30
done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 4000
test "$(df -B1 --output=avail . | tail -1)" -gt 42500000000
exec timeout 1080 taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 .artifacts/env/phasecoder-gpu/bin/python -IB audit/completion-20261203/phasecoder/replay/run.py
