#!/usr/bin/env bash
# SPATEX official test sets (PROTOCOL.md "Registered 2026-12-02 01:42 KST"): SRP-PHAT label caches on CPU, per installation and
# subset (eval_doa_preservation --build_label_cache returns before any CUDA call; tools/spatex_figure2.py arguments), with
# --max_n_mics = the subset's meta.json value. At most 7 processes at once (single-thread, nice 10).
set -uo pipefail
R=/home/yereum/speech-official-XyMSS1
O=$R/outputs/spatex-official-20261202
tree=$R/src/spatex
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TORIO_USE_FFMPEG_VERSION=5
cd "$tree"
budget() { case $1 in 9ch_*) echo 9;; 10ch_*) echo 10;; *) echo 8;; esac; }
for I in A B; do
  case $I in A) py=$R/env/spatex-gpu/bin/python ;; B) py=$R/env/spatex-gpu-b/bin/python ;; esac
  for subset in 1_4ch_fixed 3_var_match 4_var_unmatch 9ch_match 9ch_unmatch 10ch_match 10ch_unmatch; do
    d=$O/eval-$I/doa-$subset; mkdir -p "$d"
    [ -s "$d/labels.csv" ] && { echo "$I $subset exit 0 (exists)" >> "$O/logs/label-caches.exit"; continue; }
    (nice -n 10 "$py" -m src.training.eval_doa_preservation --build_label_cache --output_root "$d" --project_root "$tree" \
        --testset "$O/Testset/seg_2s/$subset" --num_samples 500 --max_n_mics "$(budget $subset)" --label_cache "$d/labels.csv" \
        --device cuda:0 --n_workers 0 --batch_size 2 > "$d/labels.log" 2>&1; echo "$I $subset exit $?" >> "$O/logs/label-caches.exit") &
    while [ "$(jobs -rp | wc -l)" -ge 7 ]; do wait -n; done
  done
done
wait
echo "labels done $(date '+%F %T')"
