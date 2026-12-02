#!/usr/bin/env bash
# SPATEX fixed-4 INDEPENDENT RETRAIN (reduced scale): one evaluation of the checkpoint selected by the registered rule
# (PROTOCOL.md "Registered 2026-12-02 10:19 KST", selection: highest validation SI-SNRi, exact tie -> later epoch; no test number
# is used). Same official commands as the variable-array runs of 01:42 (recipes/spatex_official_20261202_gpu.sh) on the released
# 1_4ch_fixed set: run_testsets --paper_metrics --detailed (eval batch 8, AMP as released) and eval_doa_preservation offsets
# 0, -5, 5, -10, 10, -15, 15 (--max_n_mics 8 --batch_size 2 --n_workers 0, 2 parallel), the existing installation-A SRP-PHAT label
# cache. Experiment folder experiments/spatex_fixed4_indep_reduced (gitignored) = byte copy of configs/spatex_fixed4.json; the
# checkpoint is passed by absolute path. run_testsets (batch 8, ~12.4 GB) under the EXCLUSIVE lease (<= 10 min); the DOA runs
# under the L lease (2 x ~4-5 GB). Label: "INDEPENDENT RETRAIN
# (reduced scale), not the authors' fixed-array checkpoint".
#   setsid nohup bash recipes/spatex_fixed4_eval_20261202.sh >> .artifacts/outputs/spatex-fixed4-retrain-20261202/eval/eval.log 2>&1 < /dev/null &
set -uo pipefail
if [[ ${1-} != --loaded-job-script ]]; then
    exec bash -c "$(<"$0")" "$0" --loaded-job-script "$@"
fi
shift
R=/home/yereum/speech-official-XyMSS1
tree=$R/src/spatex
X=$R/outputs/spatex-fixed4-retrain-20261202/run
F=$R/outputs/spatex-fixed4-retrain-20261202/eval
O=$R/outputs/spatex-official-20261202
D=$R/data/spatex-official-testsets-e644e84
py=$R/env/spatex-gpu/bin/python
exp=spatex_fixed4_indep_reduced
leases=(flock "$R/large-gpu.lock" flock "$R/dicow-second-gpu.lock")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TORIO_USE_FFMPEG_VERSION=5
say() { echo "== $(date '+%F %T') $*"; }
mkdir -p "$F"
[ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && [ "$(git -C "$tree" rev-parse HEAD)" = 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05 ] \
    || { say "official tree not clean: stop"; exit 1; }
(cd "$D/extracted" && sha256sum --quiet -c "$D/files.sha256") || { say "released test sets differ from files.sha256: stop"; exit 1; }
[ -s "$O/eval-A/doa-1_4ch_fixed/labels.csv" ] || { say "label cache missing: stop"; exit 1; }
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
cp -n "$tree/configs/spatex_fixed4.json" "$tree/experiments/$exp/config.json"
cmp -s "$tree/configs/spatex_fixed4.json" "$tree/experiments/$exp/config.json" || { say "experiment config differs from release: stop"; exit 1; }
say "selected checkpoint $ckpt; step 1 run_testsets: waiting for the EXCLUSIVE lease (<= 10 min hold)"
(cd "$tree" && "${leases[@]}" bash -c '
    py=$1; exp=$2; ckpt=$3; F=$4; O=$5
    echo "== $(date "+%F %T") EXCLUSIVE lease acquired"
    "$py" -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" > "$F/cuda-check.txt" 2>&1
    timeout 600 nice -n 10 "$py" -m src.training.run_testsets "$exp" --testset_root "$O/Testset" --segment seg_2s --subsets 1_4ch_fixed \
        --checkpoint "$ckpt" --paper_metrics --out_root "$F/run_testsets" --use_cuda --gpu_ids 0 --n_workers 0 \
        --detailed --detailed_out_root "$F/per_scene" > "$F/run_testsets.log" 2>&1
    echo "== $(date "+%F %T") run_testsets exit $?; releasing the EXCLUSIVE lease"' _ "$py" "$exp" "$ckpt" "$F" "$O")
say "step 2 eval_doa_preservation (7 offsets, 2 parallel, ~4-5 GB each): waiting for the L lease"
(cd "$tree" && flock "$R/large-gpu.lock" bash -c '
    py=$1; exp=$2; ckpt=$3; F=$4; O=$5; tree=$6
    echo "== $(date "+%F %T") L lease acquired"
    doa() { local off=$1 dest=$F/doa-1_4ch_fixed/offset-$(printf "%+d" $1); mkdir -p "$dest"
        nice -n 10 "$py" -m src.training.eval_doa_preservation "$exp" --offsets "$off" --pretrain_path "$ckpt" \
            --output_root "$dest" --project_root "$tree" --testset "$O/Testset/seg_2s/1_4ch_fixed" --num_samples 500 \
            --max_n_mics 8 --label_cache "$O/eval-A/doa-1_4ch_fixed/labels.csv" --device cuda:0 --n_workers 0 --batch_size 2 \
            > "$dest.log" 2>&1; echo "1_4ch_fixed $off exit $?" >> "$F/doa-exit-codes.txt"; }
    rm -f "$F/doa-exit-codes.txt"
    for off in 0 -5 5 -10 10 -15 15; do doa $off & while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done; done; wait
    sort "$F/doa-exit-codes.txt"
    echo "== $(date "+%F %T") releasing the L lease"' _ "$py" "$exp" "$ckpt" "$F" "$O" "$tree")
[ -z "$(git -C "$tree" status --porcelain --untracked-files=no)" ] && say "tree still clean" || { say "official tree changed"; exit 1; }
say "EVAL_DONE"
