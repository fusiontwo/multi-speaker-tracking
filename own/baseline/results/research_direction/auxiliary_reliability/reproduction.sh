#!/usr/bin/env bash
# Recreate the evaluation from immutable sprint parameters, local audio and checkpoints.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
base=$(cd "$here/../../.." && pwd)
if [[ $# -gt 1 ]]; then echo 'Usage: reproduction.sh [new-output-directory]' >&2; exit 2; fi
if [[ $# == 1 ]]; then
    if [[ -e "$1" ]]; then echo 'Output path already exists.' >&2; exit 2; fi
    mkdir -p "$1"
    RELIABILITY_OUT=$(cd "$1" && pwd)
else
    RELIABILITY_OUT=$(mktemp -d /dev/shm/aux-reliability-replay.XXXXXXXX)
fi
AUX_EXISTENCE_SCRATCH=$(mktemp -d /dev/shm/aux-reliability-features.XXXXXXXX)
export RELIABILITY_OUT AUX_EXISTENCE_SCRATCH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$base"
echo "Rebuilding in $RELIABILITY_OUT"
for stage in adjudicate witness_controls negative_controls offset_artifacts mc_artifacts meetings known_meetings additional_meetings crossview evaluate bias_and_risk diagnostics time_verifier room_transfer oracle_intervals recording_hashes figures validate; do
    echo "Running $stage"
    .venv/bin/python "$here/code/$stage.py"
done
.venv/bin/python "$here/code/compare_replay.py" "$here"
