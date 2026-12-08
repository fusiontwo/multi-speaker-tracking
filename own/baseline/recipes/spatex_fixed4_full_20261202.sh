#!/usr/bin/env bash
# SPATEX fixed-4 FULL-SCALE training, PREPARED ONLY (Gate 5; PROTOCOL.md 2026-12-02 18:53 registration). NOT TO BE STARTED until the
# disk is resolved (needs ~6 GB for checkpoints + logs on top of the 8-GB floor) and the GPU lease policy allows one process per
# epoch (~2.3 h hold) -- or a separately validated mid-epoch checkpoint overlay exists.
# Release config configs/spatex_fixed4.json with local data paths, three workers and eight accumulated logical ranks.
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
       SPATEX_CHECKPOINT_EVERY_STEPS=100 SPATEX_CKPT_BLOCKS=1 SPATEX_MEM_FRACTION=0.711 SPATEX_SEGMENT_EPOCHS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PRA_NUM_THREADS=1
say() { echo "== $(date '+%F %T') $*"; }
guards() {
    local mem
    mem=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$mem" -ge 12 ] || { say "MemAvailable ${mem} GiB < 12: stop"; return 1; }
    python3 -B "$T/../training_disk_preflight.py" "$X" --data 0 \
        --checkpoints "$(( (100 - e) * 56000000 ))" --temporary 120000000 \
        --reserve 8000000000 --capture-seconds 30274  # reserve >=31 GB for the next RECOVER-16 night
}
[ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && [ "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05 ] \
    || { say "official tree not clean at 9d0cd2d5: stop"; exit 1; }
gate4=$R/outputs/spatex-fixed4-retrain-20261202/gates/gate4.json
if ! python3 -B - "$gate4" <<'PYGATE'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    sys.exit("Gate 4 validation evidence is missing")
result = json.loads(path.read_text())
if result.get("mode") != "val" or result.get("gate4_pass") is not True:
    sys.exit("Gate 4 validation has not passed")
PYGATE
then exit 1; fi
mkdir -p "$X"
if [ ! -s "$X/config.json" ]; then
    "$py" -I -B - "$tree/configs/spatex_fixed4.json" "$X/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
for k in ('train_data', 'val_data', 'test_data'):
    c[k]['input_dir'] = '/home/yereum/speech-official-XyMSS1/data/librispeech-spatex-train/LibriSpeech'
c['n_workers'] = 3
c['gradient_accumulation_steps'] = 8
c['single_device_ddp_ranks'] = 8
json.dump(c, open(sys.argv[2], 'w'), indent=2)
PY
fi
for ((e = 0; e <= 99; e++)); do
    [ -s "$X/$e.pt" ] && continue
    guards || exit 1
    say "epoch $e: waiting for the EXCLUSIVE lease"
    (
        exec 9>"$R/large-gpu.lock" 8>"$R/dicow-second-gpu.lock"
        flock 9 && flock 8 || exit 1
        guards || exit 1
        local_clients=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) || exit 1
        [ -z "$local_clients" ] || { say "GPU already has compute clients: $local_clients"; exit 1; }
        gpu_memory=$(nvidia-smi -i 0 --query-gpu=memory.total,memory.free --format=csv,noheader,nounits) || exit 1
        IFS=, read -r total_mib free_mib <<< "$gpu_memory"
        say "GPU total/free MiB: $total_mib/$free_mib"
        # The measured validation allocator peak was 9,432 MiB across two segments.
        (( free_mib >= 9432 && total_mib * 711 / 1000 >= 9432 )) || exit 1
        say "lease acquired for epoch $e"
        cd "$tree" || exit 1
        taskset -c 12-15 nice -n 10 "$py" -I -B "$T/train_overlay.py" "$X" --use_cuda --gpu_ids 0 --start_epoch "$e"
    ) >> "$X/epoch-$e.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ] || [ ! -s "$X/$e.pt" ]; then say "epoch $e failed (exit $rc): stop"; exit 1; fi
    say "epoch $e done"; sleep 30
done
say "FULL_TRAINING_DONE"
