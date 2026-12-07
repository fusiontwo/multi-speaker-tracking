#!/bin/bash
set -eu
exec 7<.artifacts/large-gpu.lock
flock -n 7
exec 8<.artifacts/dicow-second-gpu.lock
flock -n 8
export HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0 TORIO_USE_FFMPEG_VERSION=5
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python="$(realpath .artifacts)/env/diarizen-independent/bin/python"
output="$(realpath .artifacts)/outputs/diarizen-independent-aishell4-soxr"
args=(recipes/ami.py diarizen aishell4 "$output"
      --diarizen-batch 4 --sox-repeatable --share-identical-mono "$(realpath .artifacts)/outputs/diarizen-aishell4-soxr")
python3 -IB audit/resolution-20261207/diarizen_repeatable.py prepare "$python" "${args[@]}"
taskset -c 6,7 "$python" -B "${args[@]}" --resume
python3 -IB audit/resolution-20261207/diarizen_repeatable.py summarize
