#!/usr/bin/env bash
# Regenerate all three author conditions without writing into the installed source checkout.
set -euo pipefail
out=$(realpath -m "${1:?new results path}")
work=$(realpath -m "${2:?new workspace for source and generated data}")
mkdir -p "$out" "$work"
git clone --quiet --no-checkout vendor/spatex "$work/source"
git -C "$work/source" checkout --quiet --detach 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05
mkdir -p "$work/source/experiments/spatex_variable"
ln -s ../../configs/spatex_variable.json "$work/source/experiments/spatex_variable/config.json"
ln -s ../../checkpoints/spatex_variable.pt "$work/source/experiments/spatex_variable/85.pt"
host=(../acoustic-spatial-linguistic*/)
python=.venv-gpu/bin/python
envargs=(env PYTHONPATH="$work/source:$PWD/.runtime/spatex" MPLBACKEND=Agg)
subsets=(1_4ch_fixed 3_var_match 4_var_unmatch)
bash scripts/run_rebuild_guarded.sh "${envargs[@]}" "$python" -m src.training.build_testsets --librispeech_root "${host[0]}data/LibriSpeech" --out_root "$work/audio" --segments 2 --num_samples 500 --subsets "${subsets[@]}" --n_workers 2
bash scripts/run_rebuild_guarded.sh --gpu "${envargs[@]}" "$python" -m src.training.run_testsets spatex_variable --testset_root "$work/audio" --segment seg_2s --subsets "${subsets[@]}" --num_samples 500 --checkpoint 85.pt --paper_metrics --use_cuda --gpu_ids 0 --out_root "$out/metrics" --detailed --detailed_out_root "$out/details"
