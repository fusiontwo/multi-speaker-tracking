#!/usr/bin/env bash
# DiCoW DiariZen-segment conditions with the official segment driver (PROTOCOL.md, registered 2026-11-29 01:42): driver, then the
# official one-process decode on its segments, installation a then b. Starts when recipes/remediation_gpu_queue_rest.sh has
# finished (DiariZen batch 32, then the DiCoW oracle conditions). Exit codes logged; non-zero if any step failed.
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
         [ $code -eq 0 ] || failed+=("$name"); return $code; }
until grep -q 'remaining queue done' "$r/logs/remediation-gpu-rest.log" 2>/dev/null; do sleep 60; done
for installation in a b; do
    for run in dicow-lsmix-1-diar-direct-ctc-native dicow-lsmix-2-diar-direct-ctc-native dicow-ami-sdm-diar-direct-ctc-native dicow-ami-ihm-diar-direct-ctc-native; do
        step "dicow official driver $installation $run" python3 -u tools/dicow_official_diar.py "$run" --installation "$installation" &&
        step "dicow official decode $installation $run" python3 -u tools/dicow_official_full.py "$run" --installation "$installation"
    done
done
step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
echo "== follow-up 3 done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
