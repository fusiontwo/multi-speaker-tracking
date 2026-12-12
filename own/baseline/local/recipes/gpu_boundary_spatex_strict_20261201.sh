#!/usr/bin/env bash
# PHASE 4 GPU order (PROTOCOL.md 2026-11-30 PHASE 4 registration, item 6): pause the DiCoW out-of-scope queue shell ($1) between
# steps (SIGSTOP; its running step continues to the end), keep it paused while the SPATEX Strict attempt (PROTOCOL 2026-12-01 CE1 registration) uses the GPU, and resume
# it when .artifacts/outputs/spatex-strict-20261201/GPU_DONE exists, or after at most 6 hours of pause, or on any exit.
#   setsid nohup bash recipes/gpu_boundary_spatex_research_20261130.sh <dicow queue pid> >> .artifacts/logs/gpu-boundary-spatex-strict-20261201.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
queue_pid=$1
base=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$base"
r=$(readlink -f .artifacts)
say() { echo "== $(date '+%F %T') $*"; }
exec 9>"$r/gpu-boundary.lock"
if ! flock -n 9; then say "another boundary instance holds the lock; exit"; exit 0; fi
paused=0
resume() { if [ $paused = 1 ]; then kill -CONT "$queue_pid" && say "DiCoW queue $queue_pid resumed"; paused=0; fi; }
trap resume EXIT
trap 'exit 143' TERM INT HUP
kill -STOP "$queue_pid" && paused=1 && say "DiCoW queue $queue_pid paused between steps (its running step continues)"
while ps --ppid "$queue_pid" -o stat= 2>/dev/null | grep -qv '^Z'; do sleep 15; done
say "DiCoW step ended; GPU free for the PHASE 4 checks"
start=$(date +%s)
until [ -e "$r/outputs/spatex-strict-20261201/GPU_DONE" ]; do
    [ $(( $(date +%s) - start )) -ge 21600 ] && { say "6 hours without GPU_DONE: resuming DiCoW"; break; }
    sleep 30
done
say "GPU_DONE seen or timeout; resuming"
