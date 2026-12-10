#!/usr/bin/env bash
# Nemotron Track B, "OFFICIAL MODEL — MEMORY-FORCED max_batch_dur" (user decision 2026-11-30 about 20:05; PROTOCOL.md registration
# of 20:1x; never a Strict PASS). Runs only the two missing installation-B (cu12 stack) conditions of the approved scope, AMI SDM
# 0.64 s and 0.32 s, with the same official procedure as every existing run (tools/run_nemo_latencies.py: recipes/nemotron.py =
# the official e2e_diarize_speech.py with the card's arguments plus max_batch_dur=3000, then the official scorer
# recipes/nemo_score.py), at a DiCoW step boundary: the DiCoW queue shell ($1) is paused (SIGSTOP; its running step continues),
# the runs start when that step has ended, and the queue resumes on any exit. No table refresh (deferred).
#   setsid nohup bash recipes/nemotron_trackb_20261130.sh <dicow queue pid> >> .artifacts/logs/nemotron-trackb-20261130.log 2>&1 < /dev/null &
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
say() { echo "== $(date '+%F %T') $*"; }
exec 9>"$r/gpu-boundary.lock"
if ! flock -n 9; then say "another boundary instance holds the lock; exit"; exit 0; fi
paused=0
resume() { if [ $paused = 1 ]; then kill -CONT "$queue_pid" && say "DiCoW queue $queue_pid resumed"; paused=0; fi; }
trap resume EXIT
trap 'exit 143' TERM INT HUP
kill -STOP "$queue_pid" && paused=1 && say "DiCoW queue $queue_pid paused between steps (its running step continues)"
while ps --ppid "$queue_pid" -o stat= 2>/dev/null | grep -qv '^Z'; do sleep 15; done
say "DiCoW step ended; GPU boundary"
bash recipes/host_state_20261129.sh before-nemotron-trackb
say "start: nemotron cu12 sdm 0.64 0.32 (installation B, max_batch_dur=3000)"
python3 -u tools/run_nemo_latencies.py sdm --latencies 0.64 0.32 --stack cu12 --gpu-lock "$r/large-gpu.lock"; code=$?
say "end: nemotron cu12 sdm 0.64 0.32 exit $code"
for l in 0.64 0.32; do f=$r/outputs/nemo-official-cu12-sdm-$l/score.json; [ -f "$f" ] && say "score $l: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: v for k, v in d.items() if 'DER' in k})" "$f" | cut -c1-200)"; done
bash recipes/host_state_20261129.sh after-nemotron-trackb
exit $code
