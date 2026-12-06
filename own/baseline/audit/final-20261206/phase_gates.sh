#!/bin/bash
set -euo pipefail
d=audit/final-20261206
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB "$d/phase_matched_exposure.py"
[[ -s "$d/phase/matched-transfer-24k/comparison.json" ]] || exit 74
for layout in tile repeat repeat-recovered; do
  if [[ "$layout" == repeat-recovered ]] && python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); sys.exit(not any(json.loads((p/a/"decision.json").read_bytes())["passed"] for a in ("tile","repeat")))' "$d/phase/registered-gate4"; then
    break
  fi
  taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB "$d/phase_gate4.py" "$layout"
  [[ -s "$d/phase/registered-gate4/$layout/decision.json" ]] || exit 74
done
