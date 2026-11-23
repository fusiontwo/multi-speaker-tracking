#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYANNOTE_METRICS_ENABLED=0 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cpu() { .venv/bin/python -um "experiments.scope.$1" "${@:2}"; }
gpu() { .venv-gpu/bin/python -u -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("experiments.scope."+sys.argv.pop(1),run_name="__main__")' "$@"; }
phase() { JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -um "experiments.scope.$1"; }
case "${1:-verify}" in
  verify) .venv/bin/python -m experiments.scope.receipt "${@:2}" ;;
  report) cpu report ;;
  measure)
    : "${2:?Specify a NEW directory on a volume with room for new results}"
    export SCOPE_RESULTS
    SCOPE_RESULTS=$(realpath -m "$2")
    mkdir "$SCOPE_RESULTS"
    cp configs/scope/endpoints.json "$SCOPE_RESULTS/endpoints.json"
    export SCOPE_SCRATCH
    SCOPE_SCRATCH=$(mktemp -d /dev/shm/scope-replay.XXXXXXXX)
    community_env=(../acoustic-spatial*/.venv-community/bin/python)
    community() { "${community_env[0]}" -um "experiments.scope.$1" "${@:2}"; }
    cpu common
    cpu provenance
    gpu waveforms
    community frontend
    cpu asr
    phase spatial
    gpu language
    gpu language --no-history
    community profile pyannote
    gpu profile spatialnet
    phase profile_phase
    cpu policy
    cpu evaluate
    cpu inference_audit
    gpu checks
    cpu report
    ;;
  *) echo 'Usage: scope_feasibility.sh {verify [--private]|report|measure NEW_DIRECTORY}' >&2; exit 2 ;;
esac
