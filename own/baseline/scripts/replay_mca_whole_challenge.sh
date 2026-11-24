#!/usr/bin/env bash
set -euo pipefail
stage=${1:?front, adapt or recognize}
roster=${2:?published roster directory}
work=${3:?new model work directory}
evidence=${4:?recording evidence directory}
teacher=${5:?trained teacher directory}
shift 5
recognition_args=("$@")
if (( ${#recognition_args[@]} )) && [[ $stage != recognize ]]; then exit 2; fi
runner=(bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH=.venv-gpu/lib/python3.11/site-packages:.venv/lib/python3.11/site-packages .venv-gpu/bin/python -u -m scripts.replay_mca_whole_challenge)
mapfile -t keys < <(.venv/bin/python -c 'import json,sys;print(*sorted(v["session"]+"/"+v["recording"] for v in json.load(open(sys.argv[1]))),sep="\n")' "$roster/roster.json")
[[ ${#keys[@]} == 160 ]]
options=()
case "$stage" in
    front) batch=1; options=(--frequency-block 16) ;;
    adapt)
        batch=1
        # The training and organizer scoring subprocesses select different Python environments.
        # Each interpreter must import its own pandas, torch and dependencies.
        runner=(bash scripts/run_rebuild_guarded.sh --gpu env PYTHONPATH= .venv-gpu/bin/python -u -m scripts.replay_mca_whole_challenge)
        ;;
    recognize) batch=1; options=("${recognition_args[@]}") ;;
    *) exit 2 ;;
esac
for ((offset=0;offset<160;offset+=batch)); do
    stop=$((offset+batch)); if ((stop>160)); then stop=160; fi
    if [[ $stage == adapt ]]; then
        while [[ ! -s $teacher/teacher_manifest.json || ! -s $work/kd/test/${keys[offset]}/synthesis/complete.json ]]; do sleep 45; done
    elif [[ $stage == recognize ]]; then
        while [[ ! -s $work/kd/test/${keys[offset]}/adapted/complete.json ]]; do sleep 45; done
    fi
    while true; do
        if "${runner[@]}" "$stage" "$roster" "$work" "$evidence" --first "$offset" --stop "$stop" --teacher "$teacher" "${options[@]}"; then
            break
        else
            status=$?
            if [[ $stage != recognize || $status != 75 ]]; then exit "$status"; fi
            sleep 30
        fi
    done
done
if [[ $stage == recognize ]]; then
    bash scripts/run_rebuild_guarded.sh .venv/bin/python -m scripts.replay_mca_whole_challenge score "$roster" "$work" "$evidence" "${recognition_args[@]}"
fi
