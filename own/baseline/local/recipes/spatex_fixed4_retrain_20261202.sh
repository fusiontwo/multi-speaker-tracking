#!/usr/bin/env bash
# SPATEX fixed-4 INDEPENDENT RETRAIN (reduced scale) with the block-checkpointing training compatibility overlay
# (PROTOCOL.md "Registered 2026-12-02 10:19 KST: SPATEX fixed-4 reduced-scale independent retrain ...").
# Official trainer src.training.train (tree 9d0cd2d5, byte-identical) run through tools/spatex_fixed4_compat/train_overlay.py.
# One segment = one process = one epoch: epoch 0 3,600 scenes (--n_train_items 3599, 450 optimizer steps at accumulation 8),
# epochs 1-2 2,400 scenes (--n_train_items 2399, 300 steps; amendment 11:11) + the full 1,000-scene validation + official checkpoint <epoch>.pt, then exit and release the lease.
# Epochs 0..1 since amendment 11:13 (run with SPATEX_RETRAIN_EPOCHS=2; default 3 was the 10:19 plan). Resumable: completed epochs (existing <epoch>.pt) are skipped; the next segment
# resumes with the official --start_epoch.
#   setsid nohup bash recipes/spatex_fixed4_retrain_20261202.sh >> .artifacts/outputs/spatex-fixed4-retrain-20261202/run/driver.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
R=/home/yereum/speech-official-XyMSS1
tree=$R/src/spatex
T=/home/yereum/proj/multi-speaker/own/baseline/tools/spatex_fixed4_compat
X=$R/outputs/spatex-fixed4-retrain-20261202/run
py=$R/env/spatex-train-gpu/bin/python
EPOCHS=${SPATEX_RETRAIN_EPOCHS:-3}
export PYTHONDONTWRITEBYTECODE=1 TORIO_USE_FFMPEG_VERSION=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       SPATEX_CKPT_BLOCKS=1 SPATEX_MEM_FRACTION=0.711 SPATEX_SEGMENT_EPOCHS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
say() { echo "== $(date '+%F %T') $*"; }
guards() {
    local mem disk
    mem=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    disk=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    [ "$mem" -ge 10 ] || { say "MemAvailable ${mem} GiB < 10: stop"; return 1; }
    [ "$disk" -ge 21 ] || { say "free disk ${disk} GB < 21: stop"; return 1; }
    return 0
}
tree_ok() {
    [ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && [ "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05 ]
}
# Amendment 11:11 (PROTOCOL.md): epoch 0 = 3,600 scenes (--n_train_items 3599); epochs >= 1 = 2,400 scenes (--n_train_items 2399)
# so that a segment stays <= 60 min while an S-lease job shares the GPU. SPATEX_WAIT_PID: wait for a running trainer to exit first.
items_for() { if [ "$1" -eq 0 ]; then echo 3599; else echo 2399; fi; }
if [ -n "${SPATEX_WAIT_PID:-}" ]; then
    say "waiting for the running trainer pid $SPATEX_WAIT_PID to exit"
    while kill -0 "$SPATEX_WAIT_PID" 2> /dev/null; do sleep 15; done
    say "pid $SPATEX_WAIT_PID exited"
    sleep 45   # let other lease holders interleave
fi
tree_ok || { say "official tree not clean at 9d0cd2d5: stop"; exit 1; }
mkdir -p "$X"
for ((e = 0; e < EPOCHS; e++)); do
    if [ -s "$X/$e.pt" ]; then say "epoch $e checkpoint exists: skip"; continue; fi
    guards || exit 1
    n_items=$(items_for $e)
    say "segment epoch $e (--n_train_items $n_items): waiting for the L lease"
    (cd "$tree" && flock "$R/large-gpu.lock" bash -c '
        echo "== $(date "+%F %T") L lease acquired (epoch '"$e"')"
        taskset -c 12-15 nice -n 10 "$0" -I "$1"/train_overlay.py "$2" --use_cuda --gpu_ids 0 --n_train_items '"$n_items"' --start_epoch '"$e"'
        rc=$?; echo "== $(date "+%F %T") trainer exit $rc (epoch '"$e"'); releasing the L lease"; exit $rc' "$py" "$T" "$X") \
        >> "$X/segment-$e.log" 2>&1
    rc=$?
    grep -a -E "^== |SEGMENT|Test:|Train: loss|Saved checkpoint|Error|error" "$X/segment-$e.log" | tr '\r' '\n' | grep -a -v "it/s" | tail -12
    if [ $rc -ne 0 ] || [ ! -s "$X/$e.pt" ]; then say "segment epoch $e failed (exit $rc): stop"; exit 1; fi
    say "segment epoch $e done"
    sleep 45   # let other lease holders (L/EXCLUSIVE) interleave before the next segment
done
tree_ok && say "official tree still clean" || { say "official tree changed: stop"; exit 1; }
say "TRAINING_DONE epochs=$EPOCHS"
