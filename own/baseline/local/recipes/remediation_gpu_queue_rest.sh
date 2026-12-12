#!/usr/bin/env bash
# Remaining steps of recipes/remediation_gpu_queue.sh after its Nemotron steps, without the SPATEX GPU steps
# (user 2026-11-28 ~23:58: no time on conditions blocked by missing official assets; SPATEX can only be an independent
# reproduction until the authors' test sets exist). Same commands, same order, same exit-code accounting.
#   started by recipes/remediation_gpu_handover.sh when the main queue reaches its SPATEX steps
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
failed=()
step() { local name=$1; shift; echo "== $(date '+%F %T') start: $name"; "$@"; local code=$?; echo "== $(date '+%F %T') end: $name exit $code";
         [ $code -eq 0 ] || failed+=("$name"); }
step "diarizen batch 32" bash recipes/remediation_diarizen_batch32.sh
for installation in a b; do
    for run in dicow-ami-sdm-oracle-ctc-native dicow-ami-ihm-oracle-ctc-native dicow-lsmix-1-oracle-ctc-native dicow-lsmix-2-oracle-ctc-native; do
        step "dicow official $installation $run" python3 -u tools/dicow_official_full.py "$run" --installation "$installation"
    done
done
step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
echo "== remaining queue done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
