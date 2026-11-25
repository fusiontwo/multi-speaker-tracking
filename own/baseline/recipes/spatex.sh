#!/usr/bin/env bash
set -euo pipefail
root=$(realpath "${ARTIFACT_ROOT:-$(dirname "$0")/../.artifacts}")
mode=${1:?choose smoke or regenerated}
case "$mode" in
    smoke) count=1; sets=(1_4ch_fixed);;
    regenerated) count=500; sets=(1_4ch_fixed 3_var_match 4_var_unmatch);;
    *) exit 2;;
esac
run=${2:-"$root/outputs/spatex-$mode"}
mkdir "$run"
src="$root/src/spatex"
cd "$src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
py="$root/env/spatex/bin/python"
"$py" -m src.training.build_testsets --librispeech_root "$root/data/libri-verified/LibriSpeech" \
    --out_root "$run/data" --segments 2 --num_samples "$count" --subsets "${sets[@]}" --n_workers 4
mkdir -p "experiments/spatex_variable"
ln -sf "$src/configs/spatex_variable.json" experiments/spatex_variable/config.json
ln -sf "$src/checkpoints/spatex_variable.pt" experiments/spatex_variable/85.pt
"$py" -m src.training.run_testsets spatex_variable --testset_root "$run/data" --segment seg_2s \
    --subsets "${sets[@]}" --checkpoint 85.pt --paper_metrics --out_root "$run/metrics" \
    --detailed --detailed_out_root "$run/per_scene"
