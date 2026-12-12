#!/bin/bash
set -eu
p=audit/completion-20261203/dicow
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python3 -IB "$p/recovery/coverage_b.py"
python3 -IB "$p/tail/check.py"
python3 -IB "$p/nsf_decision.py"
python3 -IB - "$p" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
a,b=[json.loads((p/'track-coverage'/f'{k}.json').read_bytes()) for k in ('a','b')]
print('Paired tail:',json.loads((p/'nsf-decisions.json').read_bytes())['dicow-c345fc3ce0ad1d38']['status'])
print('Track coverage fields:', list(a.keys()), list(b.keys()))
PY
