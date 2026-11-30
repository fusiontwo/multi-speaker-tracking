#!/usr/bin/env bash
# Nemotron retry after the reboot (user decision 2026-11-30 about 19:50: option (a), fresh boot, vm.swappiness=1 set by the user;
# PROTOCOL.md registration of 2026-11-30 19:5x). The same steps as nemotron() of recipes/gpu_boundary_20261129.sh (version 4),
# without the DiCoW pause (no queue runs after the reboot) and without the tmpfs step (done 2026-11-29):
#   memory gate (unchanged; any failed check: nothing runs, Nemotron stays BLOCKED) -> the one allocator smoke test (second and
#   last attempt, guards unchanged) -> only if it passed: control, feature equivalence, representatives, approved scope.
# The "tables" step is DEFERRED to one rebuild after the DiCoW zero-cost extras (a rebuild now would change DiCoW's out-of-scope
# rows mid-way). Afterwards the DiCoW zero-cost queue resumes (lowest priority); its interrupted step is repeated.
#   setsid nohup bash recipes/nemotron_after_reboot_20261130.sh >> .artifacts/logs/nemotron-after-reboot-20261130.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PATH=/home/yereum/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
L=(flock "$r/large-gpu.lock" flock "$r/dicow-second-gpu.lock")
failed=()
say() { echo "== $(date '+%F %T') $*"; }
step() { local name=$1; shift; say "start: $name"; "$@"; local code=$?; say "end: $name exit $code"; [ $code -eq 0 ] || failed+=("$name"); return $code; }
exec 9>"$r/gpu-boundary.lock"
if ! flock -n 9; then say "another boundary instance holds $r/gpu-boundary.lock; this one exits without doing anything"; exit 0; fi
say "Nemotron after-reboot instance pid $$ holds the singleton lock; swappiness $(cat /proc/sys/vm/swappiness)"

nemotron() {
    if [ "$(cat /proc/sys/vm/swappiness)" != 1 ]; then say "vm.swappiness is not 1: not run"; return 1; fi
    if ! "${L[@]}" python3 recipes/nemotron_memory_gate_20261129.py; then
        say "memory gate failed: Nemotron smoke test not run; Nemotron stays BLOCKED (resource)"
        return 1
    fi
    bash recipes/host_state_20261129.sh before-smoke-swappiness-1
    local stamp; stamp=$(date +%Y%m%d-%H%M)
    cp -p evidence/inputs/nemotron-managed-allocator-smoke-cu13.json "evidence/inputs/nemotron-managed-allocator-smoke-cu13-before-$stamp.json"
    local ok=0
    if step "nemotron allocator smoke cu13 (second and last attempt, vm.swappiness=1 by the user, guards unchanged)" "${L[@]}" bash -c \
        "python3 tools/release_own_page_cache.py --json evidence/inputs/nemotron-page-cache-release-$stamp-smoke.json && python3 -u tools/nemo_managed.py smoke cu13"; then
        ok=1
    fi
    cp -p evidence/inputs/nemotron-managed-allocator-smoke-cu13.json "evidence/inputs/nemotron-managed-allocator-smoke-cu13-$stamp.json"
    bash recipes/host_state_20261129.sh after-smoke
    if [ $ok = 1 ]; then
        release() { python3 tools/release_own_page_cache.py --json "evidence/inputs/nemotron-page-cache-release-$(date +%Y%m%d-%H%M%S)-$1.json"; }
        release control && step "nemotron cu13 control-managed" python3 -u tools/nemo_card_full_runs.py cu13:sdm:30.4:control-managed
        local features=() c s l runs
        for c in sdm ali-far nsf-sc ihm ali-near; do features+=("nemo-official-cu13-$c-30.4@cu13"); done
        release features && step "nemotron cu13 feature equivalence" python3 -u tools/nemo_full_batch_features.py "${features[@]}"
        release representatives && step "nemotron cu13 representatives (official card command)" python3 -u tools/nemo_card_full_runs.py cu13:sdm:30.4 cu13:nsf-sc:30.4:card-managed
        for s in cu13 cu12; do for c in sdm ali-far; do
            runs=()
            for l in 30.4 1.04 0.64 0.32; do [ "$s:$c:$l" = cu13:sdm:30.4 ] || runs+=("$s:$c:$l"); done
            release "$s-$c" && step "nemotron card runs $s $c (approved scope)" python3 -u tools/nemo_card_full_runs.py "${runs[@]}"
        done; done
        say "Nemotron approved-scope chain done; tables DEFERRED (one rebuild after the DiCoW extras); IHM and AliMeeting Near deferred"
    else
        say "Nemotron smoke test failed: unified-memory route stays BLOCKED (resource); not repeated"
    fi
    bash recipes/host_state_20261129.sh after-nemotron
}
nemotron || failed+=("nemotron not run")
say "NEMOTRON FINISHED: the user may restore the setting now: sudo sysctl -w vm.swappiness=60"
flock -u 9
say "starting the DiCoW zero-cost queue (lowest priority)"
setsid nohup bash recipes/dicow_official_queue_20261130_zero_cost.sh >> .artifacts/logs/dicow-official-queue-20261129.log 2>&1 < /dev/null &
say "done; failed steps: ${failed[*]:-none}"
