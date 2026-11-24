#!/usr/bin/env bash
# Repeat five epochs separately per recording using a reconstructed teacher.
set -euo pipefail
teacher=${1:?trained teacher directory}
work=${2:?device optimization and waveforms directory}
model=results/metrics/baseline_qualification/mca_spatial_repair
acceptance=results/metrics/baseline_qualification/mca_acceptance/identity_stitched/transfer/summary.json
gpu=(bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages .venv-gpu/bin/python)
for dev in mc_plaza_0 mc_rockfall_0; do
    key=MTG_32000/$dev
    "${gpu[@]}" -m experiments.notsofar_device_kd --split test --first-pair --replay-device "$key" --output "$work/kd" --teacher "$teacher"
    parent="$work/separation/$dev"
    dest="$parent/MTG_32000"
    mkdir -p "$parent"
    if [[ ! -e $parent/selected.pt ]]; then ln -s "$(realpath "$model/selected.pt")" "$parent/selected.pt"; fi
    if [[ ! -s $dest/complete.json ]]; then
        "${gpu[@]}" -m baselines.mca_dcf_ds.infer_four_stream --model-dir "$model" --session MTG_32000 --recording "$dev" --output "$dest" --acceptance "$acceptance" --adapted-device "$work/kd/test/$key/adapted"
    fi
    if [[ ! -s $dest/rttm_asr/summary.json ]]; then
        "${gpu[@]}" -c 'import sys;from pathlib import Path;from experiments.mca_rttm_words import main;main(Path(sys.argv[1]))' "$dest"
    fi
done
