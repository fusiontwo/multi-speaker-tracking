#!/bin/bash
set -eu
export P15_CONTROLLED_ON_DIVERGENCE=1
exec 8<.artifacts/large-gpu.lock
exec 9<.artifacts/dicow-second-gpu.lock
flock -n 8 && flock -n 9 || exit 75
run=(taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 .artifacts/env/phasecoder-gpu/bin/python -IB)
r=audit/completion-20261203/phasecoder/replay
if [[ -f $r/cursor.json && ! -f $r/components/loss-partial.json && ! -f $r/complete.json ]] &&
    python3 -c 'import json,sys;sys.exit(set(json.load(open(sys.argv[1]))["events"])!={"first_constant","first_plus50"})' "$r/cursor.json"; then
    "${run[@]}" "$r/components/loss.py" --committed-events
fi
if [[ ! -f $r/complete.json ]]; then "${run[@]}" "$r/run.py"; fi
if [[ -f $r/complete.json && ! -f $r/components/loss.json ]]; then "${run[@]}" "$r/components/loss.py"; fi
