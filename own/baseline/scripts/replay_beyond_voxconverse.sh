#!/usr/bin/env bash
# Follow the published alpha warm start on the complete eligible VoxConverse training partition.
set -euo pipefail
mf=${1:?VoxConverse manifest}
initial=${2:?simulated pretraining checkpoint}
out=${3:?training directory}
evidence=${4:?results directory}
mkdir -p "$out" "$evidence"
py=.venv-gpu/bin/python
envs=(env PYTHONPATH=.venv/lib/python3.11/site-packages)
guard=(bash scripts/run_rebuild_guarded.sh)
for profile in alpha1 alpha2; do
    config=baselines/beyond_der/train_config.json
    [[ $profile == alpha1 ]] || config=baselines/beyond_der/train_alpha2_config.json
    folder=$out/$profile
    for ((ep=1;ep<=150;ep++)); do
        resume=()
        trainer=baselines.beyond_der.train_cached
        if [[ -s $folder/latest.pt ]]; then
            finished=$(wc -l <"$folder/training.jsonl")
            if ((finished >= ep)); then continue; fi
            resume=(--resume)
            trainer=scripts.resume_beyond_cached
        fi
        "${guard[@]}" --gpu "${envs[@]}" "$py" -u -m "$trainer" --manifest "$mf" \
          --datasets voxconverse --config "$config" --output "$folder" --initialize "$initial" --device cuda --seed 2026 \
          --stop-after-epoch "$ep" "${resume[@]}"
    done
    test -s "$folder/completion.json"
    if [[ ! -s $folder/averaged.pt ]]; then
        "${guard[@]}" "${envs[@]}" "$py" -m baselines.beyond_der.run average --index "$folder/validation_index.json" --output "$folder/averaged.pt"
    fi
    initial=$folder/averaged.pt
    "${guard[@]}" "${envs[@]}" "$py" -m scripts.audit_beyond_count "$initial" "$evidence/vox_$profile" --manifest "$mf" --dataset voxconverse
done
