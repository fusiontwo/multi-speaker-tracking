#!/usr/bin/env bash
# Replay each stage in a fresh result directory, using the workstation's registered assets.
set -euo pipefail
stage=${1:?stage}
out=${2:?new result directory}
mkdir -p "$out"
guard=(bash scripts/run_rebuild_guarded.sh)
gpu=("${guard[@]}" --gpu)
p=.venv/bin/python
pg=.venv-gpu/bin/python
d=.runtime/repro16-diarizen/bin/python
host=(../acoustic-spatial-linguistic*/)
models=../../motivation_exp/runs/20261105_adversarial/data/models
refdir=../../motivation_exp/runs/20261105_adversarial/third_party/DiariZen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI
ami=.runtime/repro16_pristine_ami
ref=results/metrics/beyond_der_ami/references
track=results/reproduction/track_a
m=results/manifests/sessions.jsonl
case "$stage" in
community1)
    "${gpu[@]}" env HF_HUB_OFFLINE=1 .runtime/repro16-community/bin/python -m baselines.pyannote_community1.run --write-rttm "${host[0]}models/community1" "$out/community1" "$ami"/*.wav ;;
community-score)
    "${guard[@]}" "$p" -m evaluation.rebuild.benchmark "$out/community1" "$out/community_score.json" --reference "$ref"/only_words/rttms/test/*.rttm --uem "$ref"/uems/test/*.uem ;;
diarizen-v1|diarizen-v1-release|diarizen-v1-batch4|diarizen-v2|diarizen-v2-tiled|diarizen-v2-tiled-storage)
    weights=checkpoints/diarizen_s80_md
    [[ $stage != diarizen-v2* ]] || weights="$models/diarizen-wavlm-large-s80-md-v2"
    batch=()
    [[ $stage != diarizen-v1-batch4 ]] || batch=(--batch-size 4)
    [[ $stage != diarizen-v2-tiled* ]] || batch=(--feature-norm-rows 2)
    "${gpu[@]}" env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1 "$d" -m baselines.diarizen.run --write-rttm "${batch[@]}" --embedding "$models/speaker_embedding.bin" "$weights" "$out/$stage" "$ami"/*.wav ;;
diarizen-v1-score)
    "${guard[@]}" env PYTHONPATH=.runtime/dicow_scoring "$d" -m evaluation.rebuild.dicow_diar_score docs/rebuild/ami_sdm.json data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz "$out/diarizen-v1" "$out/diarizen_v1_score.json" --waveforms "$ami" ;;
diarizen-v1-reverse)
    alt=../../motivation_exp/runs/20261105_adversarial/.venv/bin/python
    mapfile -t waves < <(find "$ami" -maxdepth 1 -name '*.wav' | LC_ALL=C sort -r)
    [[ ${#waves[@]} == 16 ]]
    for wave in "${waves[@]}"; do
        "${gpu[@]}" env PYTHONHASHSEED=23 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1 "$alt" -m baselines.diarizen.run --write-rttm --feature-norm-rows 2 --embedding "$models/speaker_embedding.bin" checkpoints/diarizen_s80_md "$out/$stage" "$wave"
    done
    "${guard[@]}" "$p" -m scripts.compare_ami_replays "$out/diarizen-v1-release" "$out/$stage" "$ami" "$out/diarizen_v1_reverse_comparison.json"
    "${guard[@]}" env PYTHONPATH=.runtime/dicow_scoring "$alt" -m evaluation.rebuild.dicow_diar_score docs/rebuild/ami_sdm.json data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz "$out/$stage" "$out/diarizen_v1_reverse_score.json" --waveforms "$ami" ;;
diarizen-v2-score|diarizen-v2-tiled-score|diarizen-v2-tiled-storage-score|ls-score)
    pred=${stage%-score}
    "${guard[@]}" "$p" -m evaluation.rebuild.benchmark "$out/$pred" "$out/${pred}_score.json" --reference "$refdir/rttm" --uem "$refdir/all.uem" ;;
dicow|dicow-release|dicow-release-compact)
    masks=diarizen-v1
    [[ $stage != dicow-release* ]] || masks=diarizen-v1-release
    if [[ $stage == dicow-release-compact ]]; then
        "${guard[@]}" "$d" -m scripts.check_dicow_ctc_storage checkpoints/dicow_v3_3_turbo
        mapfile -t ids < <("$p" -c 'import json;print(*[r["session"] for r in sorted(json.load(open("docs/rebuild/ami_sdm.json")),key=lambda r:r["frames"])],sep="\n")')
        [[ ${#ids[@]} == 16 ]]
        for sid in "${ids[@]}"; do
            "${gpu[@]}" env HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$d" -m evaluation.rebuild.ami_target_asr checkpoints/dicow_v3_3_turbo docs/rebuild/ami_sdm.json "$out/$masks" "$out/$stage" --paper-joint --waveforms "$ami" --only "$sid" --compact-ctc
        done
    else
        "${gpu[@]}" env HF_HUB_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$d" -m evaluation.rebuild.ami_target_asr checkpoints/dicow_v3_3_turbo docs/rebuild/ami_sdm.json "$out/$masks" "$out/$stage" --paper-joint --waveforms "$ami"
    fi ;;
dicow-score|dicow-release-score|dicow-release-compact-score|dicow-archived-score)
    pred="$out/dicow"
    [[ $stage != dicow-release-score ]] || pred="$out/dicow-release"
    [[ $stage != dicow-release-compact-score ]] || pred="$out/dicow-release-compact"
    [[ $stage != dicow-archived-score ]] || pred="$track/dicow_turbo"
    "${guard[@]}" env PYTHONPATH=.runtime/dicow_wer_ref "$pg" -c 'import runpy,sys;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("evaluation.rebuild.dicow_timed_score",run_name="__main__")' data_external/ami_sdm/EMMA_single_channel_real_diar_ami-sdm.json "$pred" "$out/$stage.json" --complete ;;
nemo-ami|nemo-nsf)
    mf=.runtime/repro16_ami/manifest.json
    args=(--batch-size 1 --max-batch-duration 2500)
    if [[ $stage == nemo-nsf ]]; then mf=results/rebuild/notsofar_sc_inputs/manifest.json; args=(--batch-size 2 --max-batch-duration 1000); fi
    "${gpu[@]}" env PYTHONPATH=.runtime/nemotron_nemo HF_HUB_OFFLINE=1 "${host[0]}.venv-nemo/bin/python" -m baselines.nemotron3_diarization.evaluate_nemo vendor/nemo_speech checkpoints/nemotron3_diarization/Nemotron-3-Diarization.nemo "$mf" "$out/$stage" "${args[@]}"
    score_args=()
    [[ $stage == nemo-ami ]] || score_args=(--groups docs/rebuild/notsofar_sc_inputs.json)
    count=16
    [[ $stage == nemo-ami ]] || count=160
    "${guard[@]}" "$p" -m evaluation.rebuild.nemo_native_score "$mf" "$out/$stage" "$out/$stage.json" --expected "$count" "${score_args[@]}" ;;
phase)
    "${guard[@]}" env JAX_PLATFORMS=cpu .venv-phasecoder/bin/python -m evaluation.rebuild.phase_holdout .runtime/repro16_locata "$out/phase.json" ;;
spatex)
    "${guard[@]}" env PYTHONPATH=.runtime/spatex "$pg" -m evaluation.rebuild.spatex_estimated "$out/spatex.json" ;;
patse)
    "${guard[@]}" env PYTHONPATH=.venv/lib/python3.11/site-packages "$pg" -m evaluation.rebuild.patse_direction data_external/patse_simulation/first_1_each_split/manifest.json results/metrics/four_model_validation/patse/rooms_77.pt "$out/patse.json" ;;
ls)
    mkdir -p "$out/ls"
    for wave in data_external/ami_ihm/*.flac; do
        name=$(basename "$wave" .flac)
        "${guard[@]}" env PYTHONPATH=.runtime/ls_eend:.venv/lib/python3.11/site-packages CUDA_VISIBLE_DEVICES= "$pg" -m baselines.ls_eend.ami "$wave" "$out/ls/$name.json"
    done ;;
dover)
    source=.runtime/repro16_sources/dover_paper
    for seed in 17 23; do
        "${guard[@]}" env PYTHONHASHSEED="$seed" .runtime/repro16_dover_old/bin/python "$source/run.py" -i "$source"/egs/ami/rttm_test_* -o "$out/dover_$seed.rttm"
        cmp "$source/egs/ami/rttm_dl_test" "$out/dover_$seed.rttm"
    done
    "${guard[@]}" "$p" vendor/dscore/score.py -r "$source/egs/ami/ref_rttm_test" -s "$out/dover_17.rttm" --collar 0 --n_digits 4 ;;
gss-score)
    "${guard[@]}" "$p" -m scripts.reproduce_libricss_gss score "$m" results/rebuild/spatial_paper_libricss "$track/gss_separation_receipts" "$track/gss_gpu_corpus" --recognition-device cuda --output "$out/gss.json" ;;
spatial-der)
    "${guard[@]}" "$p" -m evaluation.rebuild.libricss_paper_score "$m" results/rebuild/spatial_paper_libricss "$out/spatial_der.json" --complete ;;
moss)
    "${gpu[@]}" env "PYTHONPATH=$PWD/.runtime/moss:$PWD" HF_HUB_OFFLINE=1 "$pg" -m evaluation.rebuild.aishell_long data_external/aishell4 "$out/moss" --channel mean --author-inference --batch-size 1
    "${guard[@]}" "$p" -m evaluation.rebuild.mandarin data_external/aishell4/test/TextGrid "$out/moss_fresh.json" --score-predictions "$out/moss" --complete --serving-scorer vendor/sglang_omni_metrics ;;
moss-score)
    "${guard[@]}" "$p" -m evaluation.rebuild.mandarin data_external/aishell4/test/TextGrid "$out/moss_score.json" --score-predictions results/rebuild/aishell_moss_mean --complete --serving-scorer vendor/sglang_omni_metrics ;;
dixtral-score)
    "${guard[@]}" env PYTHONPATH=.runtime/dicow_wer_ref "$pg" -c 'import runpy,sys;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("evaluation.rebuild.dixtral_asr_score",run_name="__main__")' data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz "$track/dixtral_asr" "$out/dixtral_asr_score.json"
    "${guard[@]}" env PYTHONPATH=.runtime/repro16_nsf_qa/rouge "$p" -m evaluation.rebuild.dixtral_summaries score .runtime/repro16_nsf_qa/native3/*_cutset_qa.jsonl.gz "$track/dixtral_summaries" --output "$out/dixtral_qa_score.json" ;;
spatialnet-train)
    "${gpu[@]}" env PYTHONPATH=.runtime/spatialnet_dependencies "$pg" -c 'import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("baselines.spatialnet.train_streaming",run_name="__main__")' --assets configs/spatialnet_recovered_original.json --continue-from .runtime/repro16_spatial_train --output "${3:?fresh training directory}" --stop-after-update 10110 ;;
spatialnet-score)
    a=results/metrics/libricss_original_asr_test
    b=results/metrics/final_implementation_audit
    "${guard[@]}" "$p" -m evaluation.rebuild.spatialnet_conditions "$a/inputs.jsonl" "$a/predictions.jsonl" "$b/spatialnet" "$b/spatial_test.json" "$out/spatialnet.json" ;;
mca)
    model=results/metrics/baseline_qualification/mca_spatial_repair
    acceptance=results/metrics/baseline_qualification/mca_acceptance/identity_stitched/transfer/summary.json
    for device in mc_plaza_0 mc_rockfall_0; do
        target="$out/mca/$device/MTG_32000"
        "${gpu[@]}" env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages "$pg" -m baselines.mca_dcf_ds.infer_four_stream --model-dir "$model" --session MTG_32000 --recording "$device" --output "$target" --acceptance "$acceptance" --adapted-device "results/metrics/notsofar_device_adaptation/test/MTG_32000/$device/adapted"
        link="$out/mca/$device/selected.pt"
        if [[ -e $link ]]; then
            [[ $link -ef $model/selected.pt ]]
        else
            ln -s "$(realpath "$model/selected.pt")" "$link"
        fi
        "${gpu[@]}" env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages "$pg" -c 'import sys;from pathlib import Path;from experiments.mca_rttm_words import main;main(Path(sys.argv[1]))' "$target"
    done ;;
array)
    for scene in scene0 scene1 scene2; do
        "${gpu[@]}" env PYTHONPATH=.runtime/arraydps_training:.venv/lib/python3.11/site-packages CUBLAS_WORKSPACE_CONFIG=:4096:8 "$pg" -m baselines.arraydps.run --manifest results/metrics/independent_audit/arraydps/manifest.jsonl --dataset independent-array --session "$scene" --recording ring --start 0 --duration 4 --channels 0 1 2 --speakers 2 --speaker-count-source oracle --checkpoint checkpoints/arraydps/model_ckpt.pt --steps 400 --trials 1 --deterministic-backend --seed 2026 --output "$out/array/$scene"
    done ;;
beyond-pretrain)
    "${gpu[@]}" env PYTHONPATH=.venv/lib/python3.11/site-packages "$pg" -m baselines.beyond_der.pretrain_scenes --corpus results/metrics/beyond_der_simulation_audit --output "$out/pretrain" --profile pilot --steps 128 --global-batch 2 --noam-scale 1 --seed 2026 --device cuda ;;
*) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
