#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
name=ami-encoders
command -v conda >/dev/null || { echo "Conda를 먼저 설치하세요."; exit 1; }
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Linux x86-64 전용 환경입니다."; exit 1; }
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_DEFAULT_TIMEOUT=120
if ! conda run -n "$name" python -V 2>/dev/null; then
  conda env create -f environment.yml
fi
conda run --no-capture-output -n "$name" python -m pip check
conda run --no-capture-output -n "$name" python -m tools.prepare_weights
echo "설치 완료. conda activate $name"
