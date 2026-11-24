#!/usr/bin/env bash
set -euo pipefail
proof=${1:?proof directory}
weights=${2:?official pipeline directory}
root=data_external/alimeeting_test/far_mean
identity="$proof/ali_original_far_mean.json"
out="$proof/community_ali_mean"
python=.runtime/repro16-community/bin/python
mkdir -p "$out"
while [[ ! -s "$identity" ]]; do sleep 20; done
shopt -s nullglob
all=("$root"/*.flac)
if (( ${#all[@]} != 20 )); then echo "Expected twenty AliMeeting far-field means" >&2; exit 1; fi
while :; do
    missing=()
    for path in "${all[@]}"; do
        stem=${path##*/}
        if [[ ! -f "$out/${stem%.flac}.json" ]]; then missing+=("$path"); fi
    done
    if (( ${#missing[@]} == 0 )); then break; fi
    code=0
    bash scripts/run_rebuild_guarded.sh --gpu env HF_HUB_OFFLINE=1 PYTHONHASHSEED=23 "$python" \
        -m baselines.pyannote_community1.run --device cuda --write-rttm "$weights" "$out" "${missing[@]}" || code=$?
    if (( code != 0 && code != 75 )); then exit "$code"; fi
    if (( code == 75 )); then sleep 20; fi
done
if [[ ! -s "$proof/community_ali_mean_score.json" ]]; then
    bash scripts/run_rebuild_guarded.sh "$python" -m scripts.score_community_corpora ali "$out" \
        "$proof/community_ali_mean_score.json" --far-mean "$identity"
fi
if [[ ! -s "$proof/community_ali_mean_nist.json" ]]; then
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.verify_community_ali_metrics "$out" \
        "$proof/community_ali_mean_score.json" "$proof/community_ali_mean_nist.json" --far-mean "$identity"
fi
