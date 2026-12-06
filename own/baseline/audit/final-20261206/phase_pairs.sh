#!/bin/bash
set -euo pipefail
d=audit/final-20261206
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
if python3 - "$d/phase/registered-gate4" <<'PY2'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
arms=('tile','repeat','repeat-recovered')
sys.exit(not all((p/a/'decision.json').exists() and not json.loads((p/a/'decision.json').read_bytes())['passed'] for a in arms))
PY2
then
  [[ -s "$d/phase/registered-gate4/repeat-acoustic/decision.json" ]] || taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB "$d/phase_gate4.py" repeat-acoustic
  [[ -s "$d/phase/registered-gate4/repeat-acoustic/decision.json" ]] || exit 74
  if python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$d/phase/registered-gate4/repeat-acoustic/decision.json"; then exit 0; fi
fi
if [[ -s "$d/phase/rotation-pairs/done.json" ]]; then
  exec taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 bash "$d/phase_transition.sh"
fi
exec taskset -c 4-7 env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.16 'XLA_FLAGS=--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' P15_3D_C=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB "$d/phase_pairs.py"
