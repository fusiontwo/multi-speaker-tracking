#!/usr/bin/env bash
set -euo pipefail
source_dir=$(realpath "${1:?SPATEX checkout with epoch 85 configured}")
speech=$(realpath "${2:?LibriSpeech root}")
audio=$(realpath -m "${3:?audio output}")
out=$(realpath -m "${4:?evidence output}")
mkdir -p "$out"
for geometry in matched unmatched; do
    for channels in 9 10; do
        job=(env PYTHONPATH="$source_dir:$PWD/.runtime/spatex" MPLBACKEND=Agg .venv-gpu/bin/python -u -m scripts.replay_spatex_extrapolation)
        inputs=("$source_dir" "$speech" "$audio" "$out" --geometry "$geometry" --channels "$channels")
        bash scripts/run_rebuild_guarded.sh "${job[@]}" build "${inputs[@]}" >"$out/${geometry}_${channels}mic_build.log" 2>&1
    done
done
for geometry in matched unmatched; do
    for channels in 9 10; do
        inputs=("$source_dir" "$speech" "$audio" "$out" --geometry "$geometry" --channels "$channels")
        bash scripts/run_rebuild_guarded.sh --gpu "${job[@]}" score "${inputs[@]}" >"$out/${geometry}_${channels}mic_score.log" 2>&1
    done
done
