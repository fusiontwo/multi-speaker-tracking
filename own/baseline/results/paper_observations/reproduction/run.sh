#!/usr/bin/env bash
set -euo pipefail
repro_dir=$(dirname "$(realpath "$0")")
archive_dir=$(dirname "$repro_dir")
baseline_dir=$(realpath "$archive_dir/../..")
mode=${1:---replay}
case "$mode" in --replay|--raw) ;; *) echo 'Usage: run.sh [--replay|--raw] [new output directory]' >&2; exit 2;; esac
run_dir=${2:-$(mktemp -d)}
mkdir -p "$run_dir"
if [ -n "$(ls -A "$run_dir")" ]; then echo 'Select an empty output directory to preserve previous measurements.' >&2; exit 2; fi
export PAPER_OBS_OUT=$(realpath "$run_dir")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$baseline_dir"
cpu=.venv/bin/python
gpu=.venv-gpu/bin/python
for job in inventory activity lexical; do "$cpu" "$repro_dir/$job.py"; done
if [[ "$mode" == --raw ]]; then
  "$gpu" "$repro_dir/geometry.py"
  "$gpu" "$repro_dir/aperture.py"
  "$gpu" "$repro_dir/target_probe.py"
  "$cpu" "$repro_dir/shared_inference.py"
else
  cp "$archive_dir/05_model_complementarity/shared_inference.json" "$PAPER_OBS_OUT/05_model_complementarity/"
  cp "$archive_dir/03_spatial_effectiveness/paired_bearings.csv" "$PAPER_OBS_OUT/03_spatial_effectiveness/"
  cp "$archive_dir"/04_channel_ablation/wide_*.json "$PAPER_OBS_OUT/04_channel_ablation/"
  cp "$archive_dir/06_recoverability/target_probe.csv.gz" "$PAPER_OBS_OUT/06_recoverability/"
fi
bash "$repro_dir/prepare_fonts.sh"
for job in channels cases derive thresholds sensitivity capacity probe_summary physical core_metrics shared_cohort evidence_view graphics supplement paired_observations shared_figures collection report_pdf provenance validate; do "$cpu" "$repro_dir/$job.py"; done
echo "Reproduced observations in $PAPER_OBS_OUT"
