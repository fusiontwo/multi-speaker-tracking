#!/usr/bin/env bash
# SPATEX fixed-4 INDEPENDENT RETRAIN (reduced scale): one evaluation of the checkpoint selected by the registered rule
# (PROTOCOL.md "Registered 2026-12-02 10:19 KST", selection: highest validation SI-SNRi, exact tie -> later epoch; no test number
# is used). Same official commands as the variable-array runs of 01:42 (recipes/spatex_official_20261202_gpu.sh) on the released
# 1_4ch_fixed set: run_testsets --paper_metrics --detailed (eval batch 8, AMP as released) and eval_doa_preservation offsets
# 0, -5, 5, -10, 10, -15, 15 (--max_n_mics 8 --batch_size 2 --n_workers 0, sequentially) using the installation-specific SRP-PHAT label
# cache. Experiment folder experiments/spatex_fixed4_indep_reduced (gitignored) = byte copy of configs/spatex_fixed4.json; the
# checkpoint is passed by absolute path. run_testsets (batch 8, ~12.4 GB) under the EXCLUSIVE lease (<= 10 min); the DOA runs
# under both leases (one offset uses ~4-5 GB). Label: "INDEPENDENT RETRAIN
# (reduced scale), not the authors' fixed-array checkpoint".
#   bash recipes/spatex_fixed4_eval_20261202.sh B benchmark   # separate installation B, 500 scenes
#   bash recipes/spatex_fixed4_eval_20261202.sh B doa         # seven sequential DOA offsets
#   setsid nohup bash recipes/spatex_fixed4_eval_20261202.sh >> .artifacts/outputs/spatex-fixed4-retrain-20261202/eval/eval.log 2>&1 < /dev/null &
set -euo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
B=$(cd "$(dirname "$0")/.." && pwd)
R=/home/yereum/speech-official-XyMSS1
tree=$R/src/spatex
X=$R/outputs/spatex-fixed4-retrain-20261202/run
F=$R/outputs/spatex-fixed4-retrain-20261202/eval
O=$R/outputs/spatex-official-20261202
D=$R/data/spatex-official-testsets-e644e84
installation=${1:-A}
phase=${2:-all}
case "$installation" in
    A) py=$R/env/spatex-gpu/bin/python ;;
    B) py=$R/env/spatex-gpu-b/bin/python; F=$R/outputs/spatex-fixed4-retrain-20261202/eval-B ;;
    *) echo 'expected installation A or B' >&2; exit 2 ;;
esac
case "$phase" in benchmark|doa|all) ;; *) echo 'expected benchmark, doa or all' >&2; exit 2 ;; esac
label_cache="$O/eval-$installation/doa-1_4ch_fixed/labels.csv"
exp=spatex_fixed4_indep_reduced
leases=(flock "$R/large-gpu.lock" flock "$R/dicow-second-gpu.lock")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TORIO_USE_FFMPEG_VERSION=5
say() { echo "== $(date '+%F %T') $*"; }
mkdir -p "$F"
[ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && [ "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05 ] \
    || { say "official tree not clean: stop"; exit 1; }
(cd "$D/extracted" && sha256sum --quiet -c "$D/files.sha256") || { say "released test sets differ from files.sha256: stop"; exit 1; }
[ -s "$label_cache" ] || { say "label cache missing: stop"; exit 1; }
# Selection (registered rule), from the val_metrics stored in the last checkpoint, written before any test inference.
"$py" -I - "$X" "$F/selection.json" <<'PY' || { say "selection failed: stop"; exit 1; }
import glob, json, os, sys, hashlib, torch
X, out = sys.argv[1], sys.argv[2]
ck = sorted(glob.glob(os.path.join(X, '[0-9]*.pt')), key=lambda p: int(os.path.basename(p)[:-3]))
last = torch.load(ck[-1], map_location='cpu', weights_only=False)
val = last['val_metrics']['scale_invariant_signal_noise_ratio_i']
assert len(val) == len(ck) == last['epoch'] + 1, (len(val), len(ck))
best = max(val)
epoch = max(i for i, v in enumerate(val) if v == best)   # exact tie -> later epoch
path = os.path.join(X, '%d.pt' % epoch)
sel = {'rule': 'highest validation scale_invariant_signal_noise_ratio_i (1,000 dev-clean scenes, seed 42); exact tie -> later epoch',
       'validation_si_snri_per_epoch': val, 'train_loss_per_epoch': last['train_metrics'].get('loss'),
       'selected_epoch': epoch, 'checkpoint': path, 'checkpoint_sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest()}
json.dump(sel, open(out, 'w'), indent=1)
print(json.dumps(sel))
PY
ckpt=$("$py" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$F/selection.json")
mkdir -p "$tree/experiments/$exp"
if [[ ! -f "$tree/experiments/$exp/config.json" ]]; then
    cp "$tree/configs/spatex_fixed4.json" "$tree/experiments/$exp/config.json"
fi
cmp -s "$tree/configs/spatex_fixed4.json" "$tree/experiments/$exp/config.json" || { say "experiment config differs from release: stop"; exit 1; }
if [[ $phase != doa ]]; then
    (cd "$tree" && "${leases[@]}" bash -euc '
        py=$1; exp=$2; ckpt=$3; F=$4; O=$5
        if [[ -n ${SPATEX_GPU_STOP_AT:-} ]]; then
            remaining=$(( SPATEX_GPU_STOP_AT - $(date +%s) ))
            (( remaining >= 190 )) || exit 3
        else
            remaining=600
        fi
        python3 -B "$6" "$F" --data 0 --checkpoints 0 --temporary 120000000 --reserve 8000000000 --capture-seconds 600
        nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv -l 2 > "$F/benchmark-gpu.csv" &
        monitor=$!
        trap "kill $monitor 2>/dev/null || true; date -Is" EXIT
        date -Is
        "$py" -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" > "$F/cuda-check.txt"
        timeout "$(( remaining < 600 ? remaining : 600 ))" nice -n 10 "$py" -m src.training.run_testsets "$exp" \
            --testset_root "$O/Testset" --segment seg_2s --subsets 1_4ch_fixed --checkpoint "$ckpt" --paper_metrics \
            --out_root "$F/run_testsets" --use_cuda --gpu_ids 0 --n_workers 0 --detailed --detailed_out_root "$F/per_scene" \
            > "$F/run_testsets.log" 2>&1
    ' _ "$py" "$exp" "$ckpt" "$F" "$O" "$B/tools/training_disk_preflight.py")
fi
if [[ $phase != benchmark ]]; then
    : > "$F/doa-exit-codes.txt"
    for off in 0 -5 5 -10 10 -15 15; do
        dest="$F/doa-1_4ch_fixed/offset-$(printf '%+d' "$off")"
        mkdir -p "$dest"
        rc=0
        (cd "$tree" && "${leases[@]}" bash -euc '
            py=$1; exp=$2; off=$3; ckpt=$4; dest=$5; tree=$6; O=$7; label_cache=$8
            python3 -B "$9" "$dest" --data 0 --checkpoints 0 --temporary 100000000 --reserve 8000000000 --capture-seconds 600
            remaining=600
            if [[ -n ${SPATEX_GPU_STOP_AT:-} ]]; then
                remaining=$(( SPATEX_GPU_STOP_AT - $(date +%s) ))
                (( remaining >= 300 )) || exit 3
            fi
            timeout "$(( remaining < 600 ? remaining : 600 ))" nice -n 10 "$py" -m src.training.eval_doa_preservation "$exp" \
                --offsets "$off" --pretrain_path "$ckpt" --output_root "$dest" --project_root "$tree" \
                --testset "$O/Testset/seg_2s/1_4ch_fixed" --num_samples 500 --max_n_mics 8 --label_cache "$label_cache" \
                --device cuda:0 --n_workers 0 --batch_size 2
        ' _ "$py" "$exp" "$off" "$ckpt" "$dest" "$tree" "$O" "$label_cache" "$B/tools/training_disk_preflight.py" > "$dest.log" 2>&1) || rc=$?
        echo "1_4ch_fixed $off exit $rc" >> "$F/doa-exit-codes.txt"
        [[ $rc == 0 ]] || exit "$rc"
    done
fi
[ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] || { say "official tree changed"; exit 1; }
say "EVAL_DONE installation=$installation phase=$phase"
