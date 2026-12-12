#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/phasecoder/replay
d=audit/followup-20261205
if [[ ! -s "$r/cursor.json" ]] || ! python3 -c 'import json,sys; e=json.load(open(sys.argv[1]))["events"]; sys.exit(not {"first_constant","first_plus50"}.issubset(e))' "$r/cursor.json"; then
    bash audit/run-20261205/g6.sh
fi
exec 8<.artifacts/large-gpu.lock
exec 9<.artifacts/dicow-second-gpu.lock
flock -n 8 && flock -n 9 || exit 75
run=(taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB)
if [[ ! -s "$d/phase-curriculum/complete.json" ]] && ! python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); sys.exit(not (p.is_file() and json.loads(p.read_bytes())["updates"]>=1000))' "$d/phase-curriculum/cursor.json"; then
    "${run[@]}" "$d/phase_curriculum.py" --first-thousand
fi
if [[ ! -s "$r/components/loss-partial.json" && ! -s "$r/components/loss.json" ]]; then
    "${run[@]}" "$r/components/loss.py" --committed-events
fi
if [[ ! -s "$d/phase-curriculum/complete.json" ]]; then "${run[@]}" "$d/phase_curriculum.py"; fi
[[ -s "$d/phase-curriculum/complete.json" ]] || exit 75
exec "${run[@]}" "$d/phase_transfer.py"
