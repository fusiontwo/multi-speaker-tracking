#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../../.." && pwd)
cd "$base"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
.venv/bin/python - "$here/tests" <<'PY'
import subprocess
import sys
import pytest
site = subprocess.check_output(['.venv-phasecoder/bin/python', '-c',
                              'import sysconfig;print(sysconfig.get_path("purelib"))'], text=True).strip()
sys.path.append(site)
raise SystemExit(pytest.main(['-q', '-rs', 'tests', '../tests',
                             'results/research_direction/active_discovery_sprint/tests', sys.argv[1]]))
PY
