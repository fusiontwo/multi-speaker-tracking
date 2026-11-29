#!/usr/bin/env bash
# DiCoW launcher check (PROTOCOL.md, registered 2026-11-29 00:08): after the whole-condition official oracle decodes of
# recipes/remediation_gpu_queue_rest.sh, the one batch in which one process differs from the release's 8-process launcher
# (tools/dicow_launcher_batch.py), every oracle condition of the approved scope, installation a then b.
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
until grep -q 'remaining queue done' "$r/logs/remediation-gpu-rest.log" 2>/dev/null; do sleep 60; done
for installation in a b; do
    for run in dicow-lsmix-1-oracle-ctc-native dicow-lsmix-2-oracle-ctc-native dicow-ami-sdm-oracle-ctc-native dicow-ami-ihm-oracle-ctc-native; do
        step "dicow launcher batch $installation $run" python3 -u tools/dicow_launcher_batch.py "$run" --installation "$installation"
    done
done
echo "== follow-up 4 done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
