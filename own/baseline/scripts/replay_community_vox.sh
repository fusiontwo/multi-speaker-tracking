#!/usr/bin/env bash
# Full, blind VoxConverse v0.3 test replay with the pinned Community-1 release.
set -euo pipefail
out=${1:?new or resumable output directory}
device=${2:?cpu or cuda}
host=(../acoustic-spatial-linguistic*/)
weights=${host[0]}models/community1
case "$device" in
    cpu) py="${host[0]}.venv-community/bin/python"; order=(-r); guard=(); seed=23 ;;
    cuda) py=.runtime/repro16-community/bin/python; order=(); guard=(--gpu); seed=2026 ;;
    *) exit 2 ;;
esac
mkdir -p "$out/meetings"
"$py" -m scripts.community_vox_trial prepare "$out" "$weights" "$device"
mapfile -t files < <(find data_external/beyond_voxconverse/test -maxdepth 1 -type f -name '*.wav' | LC_ALL=C sort "${order[@]}")
[[ ${#files[@]} == 232 ]]
while :; do
    missing=()
    for path in "${files[@]}"; do
        sid=${path##*/}; sid=${sid%.wav}
        if [[ ! -e "$out/meetings/$sid.json" ]]; then missing+=("$path"); fi
    done
    if (( ${#missing[@]} == 0 )); then break; fi
    code=0
    bash scripts/run_rebuild_guarded.sh "${guard[@]}" env HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=2 PYTHONHASHSEED="$seed" "$py" \
        -m baselines.pyannote_community1.run --device "$device" --write-rttm "$weights" "$out/meetings" "${missing[@]}" || code=$?
    if ((code!=0 && code!=75)); then exit "$code"; fi
    if ((code==75)); then sleep 30; fi
done
bash scripts/run_rebuild_guarded.sh "$py" -m scripts.community_vox_trial score "$out" "$weights" "$device"
