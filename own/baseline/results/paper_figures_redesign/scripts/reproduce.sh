#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
package_dir=$(realpath "$here/..")
baseline_dir=$(realpath "$package_dir/../..")
out_dir=$(realpath -m "${1:-$package_dir}")
python_bin="${PAPER_PYTHON:-$baseline_dir/.venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg SOURCE_DATE_EPOCH=1795392000
bash "$baseline_dir/results/paper_observations/reproduction/prepare_fonts.sh"
cd "$baseline_dir"
"$python_bin" "$here/measure.py" --output "$out_dir"
"$python_bin" "$here/draw.py" --output "$out_dir"
"$python_bin" "$here/publish.py" --output "$out_dir"
"$python_bin" "$here/check.py" --output "$out_dir"
