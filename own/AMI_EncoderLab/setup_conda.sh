#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
command -v conda >/dev/null || { echo "Conda is required."; exit 1; }
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Requires Linux x86-64."; exit 1; }
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_DEFAULT_TIMEOUT=180
spec=environment.yml
# Use the CUDA-enabled PyTorch wheel on NVIDIA workstations. JAX stays on CPU.
if command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q 'GPU '; then
    spec=$(mktemp --suffix=.yml)
    trap 'rm -f -- "$spec"' EXIT
    sed 's|^      - "torch @ .*|      - "torch==2.9.1"|' environment.yml > "$spec"
fi
if ! conda run -n ami-stream python -V >/dev/null 2>&1; then
    conda env create -f "$spec"
fi
conda run --no-capture-output -n ami-stream python -m pip check
conda run --no-capture-output -n ami-stream python -m tools.prepare_weights
echo "Ready. conda activate ami-stream"
