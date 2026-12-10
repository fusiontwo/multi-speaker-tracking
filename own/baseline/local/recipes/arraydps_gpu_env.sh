#!/usr/bin/env bash
set -euo pipefail
root=$(realpath "$(dirname "$0")/../.artifacts")
envdir="$root/env/${1:-arraydps-gpu}"
uv="$root/tools/bin/uv"
"$uv" venv --allow-existing --python 3.12 "$envdir"
export UV_LINK_MODE=hardlink
"$uv" pip install --python "$envdir/bin/python" torch==2.8.0 torchaudio==2.8.0 numpy==1.26.4 scipy==1.14.1 \
    soundfile==0.14.0 dotmap==1.3.30 torchiva==0.1.1 einops==0.8.1 einops-exts==0.0.4 \
    omegaconf==2.3.0 plotly==5.8.0 pandas==2.2.3 tqdm pyyaml mir_eval==0.8.2 pystoi==0.4.1 pesq==0.0.4
"$uv" pip freeze --python "$envdir/bin/python" > "$root/logs/$(basename "$envdir").freeze"
