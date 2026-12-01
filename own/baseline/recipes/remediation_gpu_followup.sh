#!/usr/bin/env bash
# Follow-up to recipes/remediation_gpu_queue.sh (2026-11-28 23:40). Two of its steps stopped for reasons that are not results:
# - "dixtral launcher control": rank 0 of LibriSpeechMix-1 decoded, then tools/dixtral_asr_runs.native_group refused the
#   interpreter because the venv had been moved from /dev/shm to disk (tools/relocate_shm.py, verified byte-identical copy) and
#   the two records spell the same file differently. The check now compares resolved paths. The control runs again in full.
# - "nemotron allocator smoke cu13": its oversubscription run was stopped by the swap-growth guard (+1.43 GiB, guard 1.0 GiB)
#   while host swap was already 7.5 of 8 GiB full; MemAvailable stayed above 40 GiB. A resource-guard stop, so it is repeated
#   unchanged, and the cu13 unified-memory chain that its gate held back runs after the main queue's Nemotron steps.
# Every step holds both GPU leases inside its own tools; the exit code of each step is logged; the queue exits non-zero if any failed.
#   systemd-run --user --collect --working-directory=<baseline> --unit=strict-remediation-followup bash recipes/remediation_gpu_followup.sh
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

step "dixtral launcher control" python3 -u tools/dixtral_launcher_control.py lsmix-1 lsmix-2 lsmix-3

# the cu13 chain after the main queue's Nemotron steps (they rerun any run they list, so nothing here repeats one of theirs)
until grep -q 'end: nemotron card runs' "$r/logs/remediation-gpu-queue.log"; do sleep 60; done
L=(flock "$r/large-gpu.lock" flock "$r/dicow-second-gpu.lock")
if step "nemotron allocator smoke cu13 (repeat after the swap guard)" "${L[@]}" python3 -u tools/nemo_managed.py smoke cu13; then
    step "nemotron cu13 control-managed" python3 -u tools/nemo_card_full_runs.py cu13:sdm:30.4:control-managed
    features=()
    for c in sdm ali-far nsf-sc ihm ali-near; do features+=("nemo-official-cu13-$c-30.4@cu13"); done
    step "nemotron cu13 feature equivalence" python3 -u tools/nemo_full_batch_features.py "${features[@]}"
    step "nemotron cu13 representatives" python3 -u tools/nemo_card_full_runs.py cu13:sdm:30.4 cu13:nsf-sc:30.4:card-managed
    rest=()
    for s in cu13 cu12; do for c in sdm ali-far ihm ali-near; do for l in 30.4 1.04 0.64 0.32; do
        [ "$s:$c:$l" = cu13:sdm:30.4 ] || rest+=("$s:$c:$l")
    done; done; done
    step "nemotron unified-memory card runs" python3 -u tools/nemo_card_full_runs.py "${rest[@]}"
fi
step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
echo "== follow-up queue done $(date '+%F %T'); failed steps: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
