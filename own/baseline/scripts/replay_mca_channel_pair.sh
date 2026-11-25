#!/usr/bin/env bash
# One target-device student, the same raw microphone files, original channel zero vs all seven.
set -euo pipefail
adapted=$(realpath "${1:?five-epoch device adaptation directory}")
output=${2:?paired evaluation directory}
session=${3:?NOTSOFAR meeting}
microphone=${4:?NOTSOFAR microphone array}
model=results/metrics/baseline_qualification/mca_spatial_repair
acceptance=results/metrics/baseline_qualification/mca_acceptance/identity_stitched/transfer/summary.json
gpu=(bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages .venv-gpu/bin/python)
mkdir -p "$output"
for mode in single all_seven; do
    dest="$output/$mode/$session"
    mkdir -p "$output/$mode"
    fusion=()
    if [[ $mode == all_seven ]]; then fusion=(--fuse-adapted-channels); fi
    if [[ ! -s $dest/complete.json ]]; then
        "${gpu[@]}" -m baselines.mca_dcf_ds.infer_four_stream --model-dir "$model" --session "$session" \
            --recording "$microphone" --output "$dest" --acceptance "$acceptance" --adapted-device "$adapted" "${fusion[@]}"
    fi
    if [[ ! -s $dest/rttm_asr/summary.json ]]; then
        "${gpu[@]}" -m experiments.mca_rttm_words --inference-root "$dest" --checkpoint "$model/selected.pt"
    fi
done
if [[ ! -s $output/comparison.json ]]; then
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.compare_mca_device \
        "$output/single/$session" "$output/all_seven/$session" "$output/comparison.json" --paired-adaptation
fi
