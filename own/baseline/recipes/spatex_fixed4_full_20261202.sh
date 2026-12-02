#!/usr/bin/env bash
# SPATEX fixed-4 FULL-SCALE training, PREPARED ONLY (Gate 5; PROTOCOL.md 2026-12-02 18:53 registration). NOT TO BE STARTED until the
# disk is resolved (needs ~6 GB for checkpoints + logs on top of the 8-GB floor) and the GPU lease policy allows one process per
# epoch (~2.3 h hold) -- or a separately validated mid-epoch checkpoint overlay exists.
# Release config configs/spatex_fixed4.json, unchanged except: data paths, n_workers 64 -> 3, gradient_accumulation_steps 8
# (micro-batch 1 = the release's per-rank batch on 8 GPUs). Full epochs (no --n_train_items): 10,000 scenes per epoch; train.py:740
# runs epochs start..99 inclusive = 100 epochs = 1,000,000 scenes = 125,000 optimizer steps; ReduceLROnPlateau from epoch 50
# (train.py:809-813); official checkpoint <epoch>.pt every epoch (train.py:842, ~55.6 MB each, ~5.6 GB total); selection as the
# release (best validation SI-SNRi). Overlay: tools/spatex_fixed4_compat (per-block activation checkpointing, Gate 2/2b PASS).
# One process = one epoch (SPATEX_SEGMENT_EPOCHS=1); resume = rerun this script (it skips epochs whose <epoch>.pt exists and
# starts the next with the official --start_epoch, which restores model, Adam, LR scheduler and GradScaler from <epoch-1>.pt).
#   setsid nohup bash recipes/spatex_fixed4_full_20261202.sh >> .artifacts/outputs/spatex-fixed4-full/driver.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
R=/home/yereum/speech-official-XyMSS1
tree=$R/src/spatex
T=/home/yereum/proj/multi-speaker/own/baseline/tools/spatex_fixed4_compat
X=$R/outputs/spatex-fixed4-full
py=$R/env/spatex-train-gpu/bin/python
export PYTHONDONTWRITEBYTECODE=1 TORIO_USE_FFMPEG_VERSION=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       SPATEX_CKPT_BLOCKS=1 SPATEX_MEM_FRACTION=0.711 SPATEX_SEGMENT_EPOCHS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
say() { echo "== $(date '+%F %T') $*"; }
guards() {
    local mem disk
    mem=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    disk=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    [ "$mem" -ge 12 ] || { say "MemAvailable ${mem} GiB < 12: stop"; return 1; }
    [ "$disk" -ge 9 ] || { say "free disk ${disk} GB < 9 (floor 8 + one checkpoint): stop"; return 1; }
}
[ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && [ "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05 ] \
    || { say "official tree not clean at 9d0cd2d5: stop"; exit 1; }
mkdir -p "$X"
if [ ! -s "$X/config.json" ]; then
    "$py" -I -B - "$tree/configs/spatex_fixed4.json" "$X/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
for k in ('train_data', 'val_data', 'test_data'):
    c[k]['input_dir'] = '/home/yereum/speech-official-XyMSS1/data/librispeech-spatex-train/LibriSpeech'
c['n_workers'] = 3
c['gradient_accumulation_steps'] = 8
json.dump(c, open(sys.argv[2], 'w'), indent=2)
PY
fi
for ((e = 0; e <= 99; e++)); do
    [ -s "$X/$e.pt" ] && continue
    guards || exit 1
    say "epoch $e: waiting for the EXCLUSIVE lease"
    (cd "$tree" && flock "$R/large-gpu.lock" flock "$R/dicow-second-gpu.lock" bash -c '
        echo "== $(date "+%F %T") lease acquired (epoch '"$e"')"
        taskset -c 12-15 nice -n 10 "$0" -I -B "$1"/train_overlay.py "$2" --use_cuda --gpu_ids 0 --start_epoch '"$e"'
        rc=$?; echo "== $(date "+%F %T") trainer exit $rc (epoch '"$e"')"; exit $rc' "$py" "$T" "$X") >> "$X/epoch-$e.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ] || [ ! -s "$X/$e.pt" ]; then say "epoch $e failed (exit $rc): stop"; exit 1; fi
    say "epoch $e done"; sleep 30
done
say "FULL_TRAINING_DONE"
