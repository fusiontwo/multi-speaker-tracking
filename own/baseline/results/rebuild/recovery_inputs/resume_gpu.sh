#!/usr/bin/env bash
set -euo pipefail
runlog=results/rebuild/recovery_inputs/runlogs
exec 9>"${XDG_RUNTIME_DIR:?}/msbaseline-cohort-queue.lock"
flock -n 9 || exit 0
while systemctl --user is-active --quiet run-u225.service; do sleep 30; done
test "$(find results/rebuild/aishell_moss_mean -maxdepth 1 -name '*.json' | wc -l)" -eq 20
scripts/run_rebuild_guarded.sh "$PWD/.venv/bin/python" -m evaluation.rebuild.mandarin data_external/aishell4/test/TextGrid docs/rebuild/aishell_moss_mean.json --score-predictions results/rebuild/aishell_moss_mean --complete --serving-scorer vendor/sglang_omni_metrics >"$runlog/moss_score.log" 2>&1
for channel in first mean; do
    out=results/rebuild/aishell_"$channel"_repeat2
    opts=()
    if [[ $channel == mean ]]; then opts=(--author-inference); fi
    scripts/run_rebuild_guarded.sh --gpu /usr/bin/env PYTHONPATH="$PWD/.runtime/moss:$PWD" HF_HUB_OFFLINE=1 "$PWD/.venv-gpu/bin/python" -m evaluation.rebuild.aishell_long data_external/aishell4 "$out" --channel "$channel" --session L_R003S01C02 --batch-size 1 "${opts[@]}" >"$runlog/moss_repeat_$channel.log" 2>&1
done
scripts/run_rebuild_guarded.sh "$PWD/.venv/bin/python" -m evaluation.rebuild.aishell_routes docs/rebuild/aishell_moss_ch0_matched.json docs/rebuild/aishell_moss_mean.json results/rebuild docs/rebuild/aishell_channel_comparison.json
imp="$PWD/../../motivation_exp/runs/20261105_adversarial"
py="$imp/.venv/bin/python"
vendor="$imp/third_party/DiariZen"
inputs=()
for f in results/rebuild/recovery_inputs/*.flac results/rebuild/recovery_inputs/*.wav; do
    sid=${f##*/}; sid=${sid%.*}
    if [[ ! -s results/rebuild/ami_diarizen_v1/$sid.json ]]; then inputs+=("$f"); fi
done
if (( ${#inputs[@]} )); then
    scripts/run_rebuild_guarded.sh --gpu /usr/bin/env PYTHONPATH="$vendor:$vendor/pyannote-audio:$PWD" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1 "$py" -m baselines.diarizen.run --embedding "$imp/data/models/speaker_embedding.bin" checkpoints/diarizen_s80_md results/rebuild/ami_diarizen_v1 "${inputs[@]}" >"$runlog/diarizen.log" 2>&1
fi
ref="$vendor/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI"
for collar in 0 0.25; do
    scripts/run_rebuild_guarded.sh "$PWD/.venv/bin/python" -m evaluation.rebuild.benchmark results/rebuild/ami_diarizen_v1 "docs/rebuild/ami_diarizen_v1_$collar.json" --reference "$ref/rttm" --uem "$ref/all.uem" --collar "$collar" >>"$runlog/diarizen_score.log" 2>&1
done
scripts/run_rebuild_guarded.sh "$PWD/.venv/bin/python" -m evaluation.rebuild.benchmark results/rebuild/ami_diarizen_v1 docs/rebuild/ami_diarizen_v1_segments.json --reference data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz --uem "$ref/all.uem" --collar 0.25 >>"$runlog/diarizen_score.log" 2>&1
scripts/run_rebuild_guarded.sh --gpu /usr/bin/env HF_HUB_OFFLINE=1 "$py" -m baselines.dicow.run checkpoints/dicow_v3_3_turbo results/rebuild/recovery_inputs/turbo_smoke/EN2002a.wav results/rebuild/recovery_inputs/turbo_smoke/activity.json --paper-joint >"$runlog/turbo_gpu.json" 2>"$runlog/turbo_gpu.log"
scripts/run_rebuild_guarded.sh --gpu /usr/bin/env HF_HUB_OFFLINE=1 "$py" -m evaluation.rebuild.ami_target_asr checkpoints/dicow_v3_3_turbo docs/rebuild/ami_sdm.json results/rebuild/ami_diarizen_v1 results/rebuild/ami_dicow_turbo --paper-joint >"$runlog/turbo_decode.log" 2>&1
scripts/run_rebuild_guarded.sh "$PWD/.venv-gpu/bin/python" -c 'import site,runpy; site.addsitedir(".venv/lib/python3.11/site-packages"); runpy.run_module("evaluation.rebuild.dicow_timed_score",run_name="__main__")' data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz results/rebuild/ami_dicow_turbo docs/rebuild/dicow_timed_ami.json --complete >"$runlog/turbo_score.log" 2>&1
