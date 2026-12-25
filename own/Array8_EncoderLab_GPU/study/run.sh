#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/array8_mpl}"
PY="${AMI_PYTHON:-$HOME/miniconda3/envs/ami-stream/bin/python}"
PLOT="${FIGURE_PYTHON:-$HOME/miniconda3/envs/invention-docs/bin/python}"
sha256sum -c study/manifest.sha256
out=logs/three_models
mode="${1:-cached}"
case "$mode" in
    wolf) ;;
    full|resume)
        if [[ "$1" == full && -d "$out" ]]; then
            mkdir -p archive/reruns
            mv "$out" "archive/reruns/$(date +%Y%m%d_%H%M%S_%N)"
        fi
        mkdir -p "$out"
        "$PY" -u -m study.infer 2>&1 | tee -a "$out/inference.log"
        "$PY" -u -m study.trace > "$out/trace.log" 2>&1
        "$PY" -u -m study.isolated > "$out/isolated.log" 2>&1
        "$PY" -m tools.check_geometry > "$out/geometry.log"
        ;;
    cached) ;;
    public)
        export ARRAY8_PUBLIC=1
        "$PY" -m study.analyze --public
        "$PLOT" -m study.render
        exit 0
        ;;
    *) echo 'Choose full, resume, cached, wolf or public' >&2; exit 2;;
esac
if [[ "$mode" != wolf ]]; then
    "$PY" -u -m study.environment "$PLOT" > "$out/environment.txt"
    "$PY" -m study.verify
    "$PY" -m study.analyze
fi
if [[ "$mode" == wolf ]] || [[ -f "${WOLF_ANNOTATION:-$HOME/Downloads/Annotation.tar.gz}" &&
    -d "${WOLF_ROOT:-../../wolf-dataset}/wolf_6/audio" ]]; then
    if [[ "$mode" == wolf || "$mode" == full ||
          ( "$mode" == resume && ! -f "$out/wolf_6_reference/run.json" ) ]]; then
        "$PY" -u -m study.mlf --infer > "$out/wolf_6_reference.log" 2>&1
    elif [[ -f "$out/wolf_6_reference/run.json" ]]; then
        "$PY" -m study.mlf
    fi
fi
"$PY" -m unittest discover -s tests -v 2>&1 | tee "$out/tests.log"
if [[ "$mode" == wolf ]]; then
    "$PLOT" -c 'from study.render import tables; tables()'
else
    "$PLOT" -m study.render
fi
"$PLOT" -m study.proof
"$PY" -m study.report
"$PLOT" -m study.validate
