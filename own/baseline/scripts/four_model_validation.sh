#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
gpu_python() {
    .venv-gpu/bin/python -u -c 'import sys, runpy; sys.path.append(".venv/lib/python3.11/site-packages"); name=sys.argv.pop(1); runpy.run_module(name,run_name="__main__")' "$@"
}
case "${1:-}" in
    patse) export CUBLAS_WORKSPACE_CONFIG=:4096:8; gpu_python experiments.patse_target_validation run ;;
    patse-recorded) export CUBLAS_WORKSPACE_CONFIG=:4096:8; gpu_python experiments.four_patse_transfer infer ;;
    patse-asr) gpu_python experiments.four_patse_transfer asr ;;
    beyond) gpu_python experiments.four_beyond_validation ;;
    beyond-diagnostics) gpu_python experiments.four_beyond_diagnostics ;;
    beyond-averaging) gpu_python experiments.four_beyond_averaging ;;
    array) .venv/bin/python -u -m experiments.four_array_validation run ;;
    array-source-images) .venv/bin/python -m experiments.four_array_source_scores ;;
    phasecoder) JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -m experiments.four_phase_validation ;;
    test) .venv/bin/python -m pytest -q tests ;;
    report) .venv/bin/python -m scripts.four_model_report ;;
    *) echo "Usage: $0 {patse|patse-recorded|patse-asr|beyond|beyond-diagnostics|beyond-averaging|array|array-source-images|phasecoder|test|report}" >&2; exit 2 ;;
esac
