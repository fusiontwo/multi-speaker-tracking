#!/usr/bin/env bash
# Run in own/baseline after linking the model, speech and environment inputs described in README.
set -euo pipefail
base=$(cd "$(dirname "$0")/../.." && pwd)
cd "$base"
if [[ $# != 1 ]]; then
    echo 'Usage: replay.sh NEW_OUTPUT_DIRECTORY' >&2; exit 2
fi
mkdir "$1"
out=$(realpath "$1")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pc=local/by_model/phasecoder
py=.artifacts/env/phasecoder/bin/python
"$py" -IB "$pc/phase_locata_ledger.py" "$out"
"$py" -IB "$pc/phase_rsl_frames.py" "$out"
"$py" -IB "$pc/phase_matched_receipt.py" "$out/matched-small.json"
src=${NEMO_EVAL_SRC:-"$base/.artifacts/src/Speech-ca3f93a516ff172e32951928aea6f96a977a7600"}
[[ -f "$src/nemo/collections/asr/metrics/der.py" ]]
env PYTHONPATH="$src:$base/.artifacts/tools/nemo-ivan-logger" \
  .artifacts/env/nemotron-official-cu13/bin/python -B local/by_model/nemotron/nemo_registered_metrics.py \
  audit/ivan-20261212/ca3f93a "$out/nemotron-card.csv"
for file in locata-frames.csv locata-aggregation.json rsl-dev-frames.csv.gz rsl-test-frames.csv.gz rsl-masks.json matched-small.json nemotron-card.csv; do
    cmp "audit/completion-20261212/$file" "$out/$file"
done
