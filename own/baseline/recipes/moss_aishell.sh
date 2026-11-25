#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "$base/.artifacts")
out=${1:?new output directory}
python_bin=${MOSS_PYTHON:-$root/env/moss/bin/python}
mkdir "$out"
out=$(realpath "$out")
raw=("$root"/data/aishell4/test/wav/*.flac)
[[ ${#raw[@]} -eq 20 ]]
for src in "${raw[@]}"; do
    name=$(basename "$src" .flac)
    mono="$out/$name.wav"
    ffmpeg -nostdin -v error -i "$src" -af "pan=mono|c0< c0+c1+c2+c3+c4+c5+c6+c7" -c:a pcm_f32le "$mono"
    sha256sum "$mono" >> "$out/preprocessing.sha256"
    flock "$root/large-gpu.lock" "$python_bin" "$base/recipes/moss.py" "$mono" "$out/$name.json" --max-new-tokens 65536 > "$out/$name.log" 2>&1
done
