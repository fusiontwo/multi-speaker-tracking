#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "$base/.artifacts")
model=${1:?environment name, e.g. dicow-paper, diarizen-gpu, spatex-gpu}
out="$root/env/${2:-$model}"
uv=${UV:-$root/tools/bin/uv}
export REPRO_ROOT="$root" UV_LINK_MODE=hardlink
spec="$base/evidence/environments/$model.txt"
python_version=$(awk 'NR==1 && $2=="Python" {print $3}' "$spec")
[[ -n "$python_version" ]]
"$uv" venv --python "$python_version" "$out"
"$uv" pip install --python "$out/bin/python" 'setuptools<81' wheel flit_core Cython numpy
# Packages built from the checked out release declare historical Torch constraints.
# The freeze records the actual compatibility run, including the installed Torch build.
if grep -q '+cpu' "$spec"; then
    temp=$(mktemp -d)
    trap 'rm -r -- "$temp"' EXIT
    grep -E '^(torch|torchaudio|torchvision)==[^ ]+\+cpu$' "$spec" > "$temp/cpu.txt"
    grep -v -F -x -f "$temp/cpu.txt" "$spec" > "$temp/pypi.txt"
    "$uv" pip install --python "$out/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu -r "$temp/cpu.txt"
    spec="$temp/pypi.txt"
fi
"$uv" pip install --python "$out/bin/python" --no-deps --no-build-isolation -r "$spec"
"$uv" pip freeze --python "$out/bin/python" > "$root/logs/$(basename "$out").freeze"
