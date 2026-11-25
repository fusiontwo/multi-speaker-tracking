#!/usr/bin/env bash
# Check the complete restored transfer corpus before one-epoch fine-tuning.
set -euo pipefail
proof_dir=${1:?receipt directory}
joint=${2:?joint manifest directory}
training=${3:?new training output}
assets=data_external/aishell4_training
ramc=data_external/magicdata_ramc
logs="$proof_dir/beyond_joint_four_dev"
domains=(ami-mix voxconverse magicdata-ramc aishell4)
sdm=()
ali=()
held_ali=()
case "${4:-}" in
    "") ;;
    --with-ami-sdm|--with-ami-sdm-and-alimeeting)
        logs="$proof_dir/beyond_joint_five_dev"
        domains+=(ami-sdm)
        sdm=(--ami-sdm data_external/ami_sdm_train_dev --ami-sdm-receipt "$proof_dir/beyond_ami_sdm_train_dev.json")
        if [[ $4 == --with-ami-sdm-and-alimeeting ]]; then
            logs="$proof_dir/beyond_joint_six_dev"
            domains+=(alimeeting-far)
            ali=(--ali data_external/alimeeting_train_dev --ali-receipts "$proof_dir/ali_original_train.json" "$proof_dir/ali_original_dev.json")
            held_ali=(--ali-test "$proof_dir/ali_original_far_mean.json")
        fi
        ;;
    *) echo "Unknown transfer corpus option" >&2; exit 2 ;;
esac
logs=${BEYOND_DEV_OUTPUT:-$logs}
mkdir -p "$logs"
run() {
    local code=0
    while :; do
        code=0
        bash scripts/run_rebuild_guarded.sh "$@" || code=$?
        case "$code" in
            0) return ;;
            75) sleep 30 ;;
            *) return "$code" ;;
        esac
    done
}
while [[ ! -s "$proof_dir/aishell4_individual.json" ]]; do sleep 30; done
while :; do
    if [[ -s "$proof_dir/aishell4_medium.json" ]]; then
        identity="$proof_dir/aishell4_training_audio.json"
        manifest="$assets/train.jsonl"
        if [[ ! -s $identity || ! -s $manifest ]]; then
            run .venv/bin/python -m scripts.finalize_aishell4_individual "$assets" "$proof_dir/aishell4_training_roster.json" \
                "$proof_dir/aishell4_individual.json" "$proof_dir/aishell4_medium.json" "$identity" >> "$logs/prepare.log" 2>&1
        fi
        break
    fi
    if [[ -s "$proof_dir/aishell4_original_flac_headers.json" && -s "$proof_dir/aishell4_original_flac_headers_trmal.json" && -s "$proof_dir/aishell4_mirror_native_pcm.json" ]]; then
        identity="$proof_dir/aishell4_training_native_pcm.json"
        manifest="$assets/train_native_pcm.jsonl"
        if [[ ! -s $identity || ! -s $manifest ]]; then
            run .venv/bin/python -m scripts.finalize_aishell4_individual "$assets" "$proof_dir/aishell4_training_roster.json" \
                "$proof_dir/aishell4_individual.json" "$proof_dir/aishell4_original_flac_headers.json" "$identity" \
                --other-headers "$proof_dir/aishell4_original_flac_headers_trmal.json" --native-pcm "$proof_dir/aishell4_mirror_native_pcm.json" >> "$logs/prepare.log" 2>&1
        fi
        break
    fi
    sleep 30
done
if (( ${#sdm[@]} )); then
    while [[ ! -s "$proof_dir/beyond_ami_sdm_train_dev.json" ]]; do sleep 30; done
fi
if (( ${#ali[@]} )); then
    while [[ ! -s "$proof_dir/ali_original_train.json" || ! -s "$proof_dir/ali_original_dev.json" ]]; do sleep 30; done
fi
run .venv/bin/python -m scripts.prepare_beyond_joint_domains .runtime/repro16_sources/ami_diarization_history "$joint" \
    --ramc "$ramc/train_dev" --ramc-receipt "$proof_dir/ramc_all_partitions.json" \
    --aishell "$manifest" --aishell-receipt "$identity" "${sdm[@]}" "${ali[@]}" >> "$logs/prepare.log" 2>&1
run .venv/bin/python -m scripts.check_beyond_split_audio "$joint/train_dev.jsonl" "$joint/audio_identity.json" \
    --ramc-test "$ramc/test_transport/paper_test/test_manifest.jsonl" --aishell-test "$proof_dir/aishell4_downmix.json" "${held_ali[@]}" >> "$logs/prepare.log" 2>&1
if [[ ! -s "$training/validation_index.json" ]]; then
    mkdir -p "$(dirname "$training")"
    if [[ -e "$training" ]]; then echo "Training directory already contains an incomplete prior run" >&2; exit 1; fi
    while :; do
        code=0
        bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv/lib/python3.11/site-packages .venv-gpu/bin/python -u -m baselines.beyond_der.train \
        --manifest "$joint/train_dev.jsonl" --datasets "${domains[@]}" \
        --config "$proof_dir/beyond_joint_four_one_epoch.json" --output "$training" \
        --initialize .runtime/audit16_beyond_64_pretrain/latest.pt --profile local_supplemental \
        --batch-statistics per_recording --seed 2026 >> "$logs/training.log" 2>&1 || code=$?
        if ((code==0)); then
            break
        fi
        if ((code!=75)); then exit "$code"; fi
        if [[ -d "$training" ]]; then
            stage=$(mktemp -d "${training}.attempt.XXXXXXXX")
            mv -T "$training" "$stage/model"
        fi
        sleep 30
    done
fi
run .venv/bin/python -m scripts.score_beyond_joint_dev "$training" "$logs/score.json" >> "$logs/score.log" 2>&1
