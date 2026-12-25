#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/array8_mpl}"
PY="${AMI_PYTHON:-$HOME/miniconda3/envs/ami-stream/bin/python}"
PLOT="${FIGURE_PYTHON:-$HOME/miniconda3/envs/invention-docs/bin/python}"
sha256sum -c review/manifest.sha256
case "${1:-cached}" in
    full)
        "$PY" -m review.verify
        "$PY" -m review.extend
        "$PY" -m review.cuda_audit
        ;;
    cached)
        (cd logs/review_v2 && sha256sum --quiet -c extension.sha256)
        "$PY" -m review.verify
        ;;
    public)
        ARRAY8_PUBLIC=1 "$PY" -m review.analyze --public
        exit 0
        ;;
    *) echo 'Options: full | cached | public' >&2; exit 2;;
esac
"$PY" -m review.compact
"$PY" -m review.runtime
"$PY" -m review.analyze
"$PY" -m unittest discover -s tests -v
"$PLOT" -m review.render
"$PLOT" -m review.proof
"$PY" -m review.report
