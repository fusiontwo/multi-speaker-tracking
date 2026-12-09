#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/uma16-observation-mpl}"
export PYTHONDONTWRITEBYTECODE=1
py=../../baseline/.artifacts/env/lseend/bin/python
"$py" -u experiment.py 2>&1 | tee reproduction-sweep.log
"$py" -u verify.py 2>&1 | tee verify.log
"$py" -u repeat.py 2>&1 | tee repeat.log
"$py" -u evaluate.py 2>&1 | tee evaluation.log
"$py" -u diagnostics.py 2>&1 | tee diagnostics.log
"$py" -u diagnostics.py --bench 2>&1 | tee benchmark.log
"$py" -u energy_selector.py 2>&1 | tee envelope.log
"$py" -u heldout.py
"$py" -u figures.py 2>&1 | tee figures.log
"$py" -u overview.py
"$py" -u audit.py
