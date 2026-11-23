#!/usr/bin/env bash
# Rebuild the result from recordings and archived proposals in a fresh directory.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
base=$(cd "$here/../../.." && pwd)
cd "$base"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ $# -gt 1 ]]; then echo 'Usage: reproduction.sh [new-output-directory]' >&2; exit 2; fi
if [[ $# == 1 ]]; then
    if [[ -e "$1" ]]; then echo 'Choose a new output directory to preserve existing results.' >&2; exit 2; fi
    mkdir -p "$1"
    AUX_EXISTENCE_OUT=$(cd "$1" && pwd)
else
    AUX_EXISTENCE_OUT=$(mktemp -d /dev/shm/aux-existence-replay.XXXXXXXX)
fi
export AUX_EXISTENCE_OUT
AUX_EXISTENCE_SCRATCH=$(mktemp -d /dev/shm/aux-existence-tables.XXXXXXXX)
export AUX_EXISTENCE_SCRATCH
echo "Results $AUX_EXISTENCE_OUT"
echo "Temporary feature tables $AUX_EXISTENCE_SCRATCH"
run() { .venv/bin/python "$here/code/$1.py" "${@:2}"; }
run cohort_aux
run seal_protocol
run extract_aux beam
run extract_aux models
run extract_aux join
run image_witness
run certify
run witness_check
run quiet_controls
run fit_aux fit
run fit_aux predict
run metrics_aux
run bench_aux
run diagnostics_aux
run cluster_check
run quiet_predictions
run paired_sources
.venv-gpu/bin/python "$here/code/parity_aux.py"
run plot_aux
run validate_aux
run revision_audit
run cli_check
run replay_check "$here"
cp "$here/figures/captions.md" "$AUX_EXISTENCE_OUT/figures/"
cp "$here/experiment_report.md" "$AUX_EXISTENCE_OUT/"
ln -s "$here/code" "$here/reproduction.sh" "$here/test_all.sh" "$AUX_EXISTENCE_OUT/"
