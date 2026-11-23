#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
out=${INDEPENDENT_AUDIT_DIR:-results/metrics/independent_audit}
mkdir -p "$out"
gpu() {
  .venv-gpu/bin/python -u -c 'import runpy,sys;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$@"
}
case "${1:-}" in
  beyond) gpu experiments.independent_beyond_audit; gpu experiments.independent_beyond_batch_fix; gpu experiments.independent_beyond_capacity ;;
  spatial)
    gpu experiments.independent_spatial_parity
    gpu experiments.independent_spatial_replay "${@:2}"
    if [[ $# == 1 ]]; then .venv/bin/python -m experiments.independent_scores spatial; fi ;;
  patse) gpu experiments.independent_patse_audit ;;
  mca)
    gpu experiments.qualify_mca_masks --model-dir results/metrics/baseline_qualification/mca_spatial_repair --output "$out/mca"
    .venv-gpu/bin/python -u -c 'import sys;sys.path.append(".venv/lib/python3.11/site-packages");from experiments import mca_separation_acceptance as job;from experiments.independent_paths import AUDIT;job.ROOT=AUDIT/"mca_sanity";job.main()' --profile transfer ;;
  equations) gpu experiments.independent_spatial_equations ;;
  phase)
    JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -um experiments.independent_phase_restore
    JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -um experiments.independent_phase_audit
    .venv/bin/python -m experiments.independent_phase_scores ;;
  array)
    if [[ ! -e "$out/arraydps/manifest.jsonl" ]]; then .venv/bin/python -m experiments.independent_array_audit render; fi
    for scene in 0 1 2; do
      if [[ ! -e "$out/arraydps/scene$scene/adapter/intermediates.json" ]]; then
        gpu experiments.independent_array_audit run "$scene"
      fi
      if [[ ! -e "$out/arraydps/scene$scene/release_adapter/intermediates.json" ]]; then
        gpu experiments.independent_array_audit corrected "$scene"
      fi
    done
    if [[ ! -e "$out/arraydps/scene0/upstream/intermediates.json" ]]; then gpu experiments.independent_array_audit upstream 0; fi
    gpu experiments.independent_array_audit score
    if [[ ! -e "$out/arraydps/scene0/adapter_probe.json" ]]; then gpu experiments.independent_array_audit probe; fi
    for mode in native eval frozen eval_frozen; do
      if [[ ! -e "$out/arraydps/scene0/release_probe_$mode.json" ]]; then gpu experiments.independent_array_release_cli --probe --mode "$mode"; fi
    done
    gpu experiments.independent_array_release_cli ;;
  array-meetings) .venv/bin/python -um experiments.independent_array_meetings ;;
  rescore) .venv/bin/python -m experiments.independent_scores meetings ;;
  tests)
    export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    gpu pytest -q tests/test_arraydps_release_graph.py tests/test_beyond_assignment_sequence.py tests/test_beyond_physical_batch.py tests/test_mca_author_mvdr.py tests/test_mca_paper_objective.py tests/test_patse_model.py
    JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("pytest",run_name="__main__")' -q tests/test_phasecoder_frame_major.py ;;
  verify) .venv/bin/python -m scripts.independent_audit_report --verify ;;
  report)
    .venv/bin/python -m scripts.independent_audit_sources
    .venv/bin/python -m scripts.independent_audit_report ;;
  *) echo 'Usage: bash scripts/independent_audit.sh {beyond|spatial|mca|patse|equations|phase|array|array-meetings|rescore|tests|report|verify}' >&2; exit 2 ;;
esac
