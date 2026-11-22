#!/usr/bin/env bash
# Run from the project root. Existing release commands are in docs/four_model_qualification.md.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
torch_module() {
  .venv-gpu/bin/python -u -c 'import sys,runpy; sys.path.append(".venv/lib/python3.11/site-packages"); name=sys.argv.pop(1); runpy.run_module(name,run_name="__main__")' "$@"
}
case "${1:-verify}" in
  capacity) torch_module experiments.method_audit_beyond && torch_module experiments.method_audit_beyond_batch ;;
  training)
    mkdir -p /dev/shm/multispeaker_method_audit
    torch_module experiments.method_train_beyond ;;
  scoring)
    for branch in original_dev physical serial; do torch_module experiments.method_score_beyond "$branch"; done ;;
  phase) JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 .venv-phasecoder/bin/python -u -m experiments.method_audit_phase ;;
  array) torch_module experiments.method_audit_array ;;
  array-level)
    .venv/bin/python -u -m experiments.method_array_asr_level original
    .venv/bin/python -u -m experiments.method_array_level
    .venv/bin/python -u -m experiments.method_array_asr_level common ;;
  test) .venv/bin/python -m pytest -q tests ;;
  report) .venv/bin/python -m experiments.method_reliability_intervals && .venv/bin/python -m scripts.method_reliability_report ;;
  verify) .venv/bin/python -m scripts.method_reliability_receipt verify ;;
  *) exit 2 ;;
esac
