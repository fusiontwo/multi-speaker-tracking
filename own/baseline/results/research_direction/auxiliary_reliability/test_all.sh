#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
cd "$here/../../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
.venv/bin/python - "$here" <<'PY'
from pathlib import Path
import subprocess
import sys
import pytest
here = Path(sys.argv[1])
site = subprocess.check_output([".venv-phasecoder/bin/python", "-c",
                                "import sysconfig;print(sysconfig.get_path('purelib'))"], text=True).strip()
sys.path.append(site)
raise SystemExit(pytest.main(["-q", "-rs", "tests", "../tests",
    str(here.parent/"active_discovery_sprint/tests"), str(here.parent/"auxiliary_existence_3h/tests"),
    str(here/"tests")]))
PY
