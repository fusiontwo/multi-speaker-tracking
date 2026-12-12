#!/usr/bin/env bash
# One safe GPU boundary in the DiCoW queue (user "Execution Continuation & System Maintenance Approval", 2026-11-29; PROTOCOL.md
# registration of 18:05). Pauses the DiCoW queue shell (pid $1) BETWEEN steps: SIGSTOP of the shell only, so its running decode
# continues to the end and only the next step waits; SIGCONT resumes it (also on any exit of this script). At the boundary:
#  1. the LSMix-1 DiariZen launcher checks a and b of recipes/dicow_diar_launcher_20261129.sh run (they wait on the GPU leases);
#  2. the five user-approved tmpfs leftovers are deleted (exact paths, no wildcard), after a last check that no process uses
#     them; RAM / swap / tmpfs use recorded before and after (evidence/inputs/tmpfs-leftover-cleanup-20261129.json);
#  3. Nemotron, only when the user has set vm.swappiness=1: state recorded, the one registered allocator smoke test (guards
#     unchanged), and only if it passed the registered approved-scope chain; failed -> BLOCKED, nothing repeated. If swappiness is
#     not 1 at this boundary the queue is resumed at once and step 3 runs at the next boundary after the user's change.
# The user restores vm.swappiness afterwards (the log says so). Every GPU step holds both leases (here or inside the tools).
# Version 2 (18:20): the first run (18:03-18:16) did step 1; its step 2 stopped before deleting anything (df header parse error);
# DiCoW was resumed at 18:16:28 because swappiness was 60. This version starts at the next DiCoW step boundary with step 2
# (recipes/tmpfs_cleanup_20261129.py, both leases) and then step 3; the smoke test runs only after the cleanup record exists,
# so swap is not full during the test (full swap would make the swap-growth guard meaningless).
# Version 3 (18:52, user message received about 18:50): one instance only (non-blocking lock .artifacts/gpu-boundary.lock, held for the whole
# run; a second start exits at once), and the smoke test runs only if SwapFree >= 3 GiB (3x the 1 GiB swap-growth guard) right
# before it, measured after the cleanup; otherwise it is not run at that boundary and DiCoW resumes.
# Version 4 (19:32, user message of about 19:30: stability first, panic_on_oom=1): the SwapFree check is part of
# recipes/nemotron_memory_gate_20261129.py (swappiness, SwapFree, MemAvailable, Committed_AS/CommitLimit, memory PSI, kernel log,
# idle GPU; read-only). Any failed check: no smoke test, Nemotron stays BLOCKED (resource), DiCoW resumes, no later attempt.
#   setsid nohup bash recipes/gpu_boundary_20261129.sh <dicow queue pid> >> .artifacts/logs/gpu-boundary-20261129.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
queue_pid=$1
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
say "boundary instance pid $$ pgid $(ps -o pgid= -p $$ | tr -d ' ') sid $(ps -o sid= -p $$ | tr -d ' ') holds the singleton lock"
paused=0
pause() { kill -STOP "$queue_pid" && paused=1 && say "DiCoW queue $queue_pid paused between steps (its running step continues)"; }
resume() { if [ $paused = 1 ]; then kill -CONT "$queue_pid" && say "DiCoW queue $queue_pid resumed"; paused=0; fi; }
trap resume EXIT
trap 'exit 143' TERM INT HUP
step_running() {  # the queue shell has a live (non-zombie) child: its current step is still running
    ps --ppid "$queue_pid" -o stat= 2>/dev/null | grep -qv '^Z'
}
wait_boundary() {
    while step_running; do sleep 15; done
    say "DiCoW step ended; GPU boundary"
}

pause
wait_boundary
# 2. tmpfs leftovers (user approval §3), at this boundary; exact paths only
step "tmpfs leftover cleanup" "${L[@]}" python3 recipes/tmpfs_cleanup_20261129.py

# 3. Nemotron (user approval §2): only with vm.swappiness = 1 set by the user
nemotron() {
    if ! python3 -c "import json,sys; sys.exit(0 if json.load(open('evidence/inputs/tmpfs-leftover-cleanup-20261129.json'))['deleted'] else 1)" 2>/dev/null; then
        say "tmpfs cleanup has not deleted the leftovers: Nemotron smoke test not run at this boundary"; return 1
    fi
    if ! "${L[@]}" python3 recipes/nemotron_memory_gate_20261129.py; then
        say "memory gate failed: Nemotron smoke test not run; Nemotron stays BLOCKED (resource); DiCoW resumes"
        say "NEMOTRON FINISHED (not run): the user restores the setting now if it was changed: sudo sysctl -w vm.swappiness=60"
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
        step "tables" bash -c 'python3 tools/results.py && python3 tools/status_levels.py'
        say "Nemotron approved-scope chain done (IHM and AliMeeting Near, outside the approved scope, deferred until after DiCoW)"
    else
        say "Nemotron smoke test failed: unified-memory route stays BLOCKED (resource); not repeated"
    fi
    bash recipes/host_state_20261129.sh after-nemotron
    say "NEMOTRON FINISHED: the user restores the setting now: sudo sysctl -w vm.swappiness=60"
}
if [ "$(cat /proc/sys/vm/swappiness)" = 1 ]; then
    nemotron || failed+=("nemotron not run")
    resume
else
    say "vm.swappiness is $(cat /proc/sys/vm/swappiness), not 1: Nemotron waits for the user's change; DiCoW resumes now"
    resume
    until [ "$(cat /proc/sys/vm/swappiness)" = 1 ]; do
        kill -0 "$queue_pid" 2>/dev/null || { say "DiCoW queue ended; waiting for the swappiness change continues without a queue"; break; }
        sleep 30
    done
    until [ "$(cat /proc/sys/vm/swappiness)" = 1 ]; do sleep 30; done
    say "vm.swappiness is 1 (set by the user)"
    if kill -0 "$queue_pid" 2>/dev/null; then pause; wait_boundary; fi
    nemotron || failed+=("nemotron not run")
    resume
fi
say "boundary done; failed steps: ${failed[*]:-none}"
