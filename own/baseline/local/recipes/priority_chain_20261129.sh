#!/usr/bin/env bash
# GPU chain of 2026-11-29 (user directives "DAILY EXECUTION DIRECTIVE" and "PRIORITY OVERRIDE — shortest completion first"):
# after the running DiariZen v2 VoxConverse installation-B batch-32 run (recipes/remediation_diarizen_batch32.sh, pid given as $1),
#  1. tables (tools/results.py, tools/status_levels.py)                                          CPU, ~1 min
#  2. Nemotron cu13 allocator smoke test, the one attempt registered in PROTOCOL.md 2026-11-29 12:10: the project's own clean page
#     cache is released (tools/release_own_page_cache.py) inside both GPU leases right before it; guards unchanged   GPU, < 1 min
#  3. new-inference check of the READY paths and of DiariZen (tools/fresh_sample_check.py community dixtral diarizen)  GPU, ~30 min
#  4. only if 2 passed: the Nemotron unified-memory chain of recipes/remediation_gpu_followup.sh, approved scope (AMI SDM,
#     AliMeeting Far) first, then the other unified-memory card runs; the page cache is released again before each step
#     (PROTOCOL.md 2026-11-29 12:22)
#  5. hands the GPU to the DiCoW queue: recipes/dicow_official_queue_20261129.sh if present, otherwise resumes the stopped
#     rest queue (pid given as $2), which continues with the DiCoW oracle decodes.
# Every GPU step holds both leases (inside the tools, or here for the smoke test). Exit codes are logged.
#   setsid nohup bash recipes/priority_chain_20261129.sh <diarizen pid> <stopped rest-queue pid> >> .artifacts/logs/priority-chain-20261129.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
diarizen_pid=$1 rest_pid=$2
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
failed=()
step() { local name=$1; shift; echo "== $(date '+%F %T') start: $name"; "$@"; local code=$?; echo "== $(date '+%F %T') end: $name exit $code";
         [ $code -eq 0 ] || failed+=("$name"); return $code; }
L=(flock "$r/large-gpu.lock" flock "$r/dicow-second-gpu.lock")
echo "== $(date '+%F %T') chain started; waiting for DiariZen pid $diarizen_pid"
while kill -0 "$diarizen_pid" 2>/dev/null; do sleep 20; done
out=$r/outputs/diarizen-v2-independent-b32-voxconverse
grep -m1 OVERALL "$out/dscore.txt" || { echo "== $(date '+%F %T') DiariZen v2 VoxConverse B has no OVERALL line"; failed+=("diarizen v2 voxconverse b"); }
step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'

stamp=$(date +%Y%m%d-%H%M)
cp -p evidence/inputs/nemotron-managed-allocator-smoke-cu13.json "evidence/inputs/nemotron-managed-allocator-smoke-cu13-before-$stamp.json"
smoke_ok=0
if step "nemotron allocator smoke cu13 (one attempt after the reboot, own page cache released first)" "${L[@]}" bash -c \
    "python3 tools/release_own_page_cache.py --json evidence/inputs/nemotron-page-cache-release-$stamp-smoke.json && python3 -u tools/nemo_managed.py smoke cu13"; then
    smoke_ok=1
fi
cp -p evidence/inputs/nemotron-managed-allocator-smoke-cu13.json "evidence/inputs/nemotron-managed-allocator-smoke-cu13-$stamp.json"

step "fresh-sample check community dixtral diarizen" python3 -u tools/fresh_sample_check.py community dixtral diarizen

release() { python3 tools/release_own_page_cache.py --json "evidence/inputs/nemotron-page-cache-release-$(date +%Y%m%d-%H%M%S)-$1.json"; }
if [ $smoke_ok = 1 ]; then
    release control && step "nemotron cu13 control-managed" python3 -u tools/nemo_card_full_runs.py cu13:sdm:30.4:control-managed
    features=()
    for c in sdm ali-far nsf-sc ihm ali-near; do features+=("nemo-official-cu13-$c-30.4@cu13"); done
    release features && step "nemotron cu13 feature equivalence" python3 -u tools/nemo_full_batch_features.py "${features[@]}"
    release representatives && step "nemotron cu13 representatives" python3 -u tools/nemo_card_full_runs.py cu13:sdm:30.4 cu13:nsf-sc:30.4:card-managed
    for s in cu13 cu12; do for c in sdm ali-far; do
        runs=()
        for l in 30.4 1.04 0.64 0.32; do [ "$s:$c:$l" = cu13:sdm:30.4 ] || runs+=("$s:$c:$l"); done
        release "$s-$c" && step "nemotron card runs $s $c (approved scope)" python3 -u tools/nemo_card_full_runs.py "${runs[@]}"
    done; done
    step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
    for s in cu13 cu12; do for c in ihm ali-near; do
        release "$s-$c" && step "nemotron card runs $s $c" python3 -u tools/nemo_card_full_runs.py "$s:$c:30.4" "$s:$c:1.04" "$s:$c:0.64" "$s:$c:0.32"
    done; done
    step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
else
    echo "== $(date '+%F %T') Nemotron unified-memory chain not run: the smoke test did not pass (stays BLOCKED, resource)"
fi

echo "== $(date '+%F %T') chain done; failed steps: ${failed[*]:-none}"
if [ -f recipes/dicow_official_queue_20261129.sh ]; then
    echo "== $(date '+%F %T') handing the GPU to recipes/dicow_official_queue_20261129.sh (the stopped rest queue $rest_pid is ended first)"
    kill -TERM "$rest_pid" 2>/dev/null; kill -CONT "$rest_pid" 2>/dev/null
    setsid nohup bash recipes/dicow_official_queue_20261129.sh >> "$r/logs/dicow-official-queue-20261129.log" 2>&1 < /dev/null &
else
    echo "== $(date '+%F %T') resuming the stopped rest queue $rest_pid (DiCoW oracle decodes)"
    kill -CONT "$rest_pid"
fi
