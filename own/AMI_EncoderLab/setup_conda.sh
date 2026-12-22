#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
name=ami-encoders
config=environment.yml
mode=all
repair=false

for option in "$@"; do
  case "$option" in
    --deps-only) mode=spatial ;;
    --repair) repair=true ;;
    *) echo "사용법: bash setup_conda.sh [--deps-only] [--repair]"; exit 2 ;;
  esac
done

command -v conda >/dev/null || { echo "Conda를 먼저 설치하세요."; exit 1; }
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Linux x86-64 전용 환경입니다."; exit 1; }
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_DEFAULT_TIMEOUT=120

if $repair; then
  conda env update -n "$name" -f "$config"
elif ! conda run -n "$name" python -V 2>/dev/null; then
  conda env create -f "$config"
fi

run_lab() { conda run --no-capture-output -n "$name" python "$@"; }
run_lab -m pip check
if [[ "$mode" == all ]]; then
  run_lab -m tools.prepare_weights
fi
echo "설치 완료. conda activate $name"
