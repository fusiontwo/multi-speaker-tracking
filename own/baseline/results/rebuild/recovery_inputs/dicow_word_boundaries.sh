#!/usr/bin/env bash
set -euo pipefail
g=scripts/run_rebuild_guarded.sh
legacy="$PWD/../../motivation_exp/runs/20261105_adversarial"
py="$legacy/.venv/bin/python"
weights="$legacy/data/models/DiCoW_v3_3_large"
work=results/rebuild/recovery_inputs
out=results/rebuild/dicow_word_boundaries
mkdir -p "$out"
"$g" --gpu /usr/bin/env HF_HUB_OFFLINE=1 "$py" -m evaluation.rebuild.conditioning "$weights" "$work/dicow_dev90" results/rebuild/community1 "$out/dicow_conditions" >"$work/runlogs/dicow_word_conditions.log" 2>&1
"$g" "$PWD/.venv/bin/python" -m evaluation.rebuild.score results/manifests/sessions.jsonl "$work/dicow_dev90" "$out" docs/rebuild/dicow_mask_words.json >"$work/runlogs/dicow_word_score.log" 2>&1
"$g" --gpu /usr/bin/env HF_HUB_OFFLINE=1 "$py" -m evaluation.rebuild.ami_target_asr "$weights" docs/rebuild/ami_sdm.json results/rebuild/ami_diarizen "$out/ami_large" >"$work/runlogs/dicow_large_boundaries.log" 2>&1
"$g" "$PWD/.venv-gpu/bin/python" -c 'import site,runpy; site.addsitedir(".venv/lib/python3.11/site-packages"); runpy.run_module("evaluation.rebuild.ami_asr_score",run_name="__main__")' docs/rebuild/ami_sdm.json ../../ami-test-data/amicorpus/ami_public_manual_1.6.2/words "$out/ami_large" docs/rebuild/ami_dicow_segment_words.json --supervisions data_external/ami_sdm/ami-sdm_supervisions_test.jsonl.gz --previous results/rebuild/ami_dicow >"$work/runlogs/dicow_large_word_score.log" 2>&1
