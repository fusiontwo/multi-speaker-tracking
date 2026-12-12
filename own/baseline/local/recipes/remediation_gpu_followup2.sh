#!/usr/bin/env bash
# Overnight 2026-11-29 (user's overnight directive): after the Dixtral launcher control, (1) Dixtral's new-inference check from an
# empty folder (tools/fresh_sample_check.py dixtral), (2) the first whole-condition DiCoW decode by the untouched official tree
# (LibriSpeechMix-1 oracle, installation a; tools/dicow_official_full.py reuses this passed decode later instead of repeating it).
# Every GPU step holds the leases inside its own tools; exit codes are logged; the queue exits non-zero if a step failed.
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-remediation-followup2 bash recipes/remediation_gpu_followup2.sh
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
until grep -q 'end: dixtral launcher control' "$r/logs/remediation-gpu-followup.log"; do sleep 30; done
step "dixtral data-path records" python3 tools/dixtral_torchrun_record.py lsmix-1 lsmix-2 lsmix-3
step "dixtral tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
step "dixtral new-inference check" python3 -u tools/fresh_sample_check.py dixtral
step "dicow official a lsmix-1 oracle" python3 -u tools/dicow_official_full.py dicow-lsmix-1-oracle-ctc-native --installation a
step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
echo "== follow-up 2 done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
