#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../../.." && pwd)
cd "$base"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
# Keep the main environment first; make the existing PhaseCoder environment's Flax/JAX available for its test.
.venv/bin/python - "$here/tests" <<'PY'
import subprocess
import sys
phase=subprocess.check_output(['.venv-phasecoder/bin/python','-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip()
sys.path.append(phase)
import pytest
raise SystemExit(pytest.main(['-q','-rs','tests',sys.argv[1],'../tests']))
PY
