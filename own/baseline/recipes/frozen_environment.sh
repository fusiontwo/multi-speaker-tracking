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
extra=()
if grep -q '+cpu' "$spec"; then extra+=(--extra-index-url https://download.pytorch.org/whl/cpu); fi
"$uv" pip install --python "$out/bin/python" --no-deps --no-build-isolation "${extra[@]}" -r "$spec"
"$uv" pip freeze --python "$out/bin/python" > "$root/logs/$(basename "$out").freeze"
