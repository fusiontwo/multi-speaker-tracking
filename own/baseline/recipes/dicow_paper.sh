#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "$base/.artifacts")
ref=$(realpath "${1:?reference cutset}")
out=${2:?new output directory}
mkdir "$out"
out=$(realpath "$out")
config=dicow_v3_beam_joint
extra=()
if [[ $# -gt 2 ]]; then
    hyp=$(realpath "$3")
    config=dicow_v3_beam_joint_diar
    extra=("data.dev_diar_cutsets=[$hyp]" "data.eval_diar_cutsets=[$hyp]")
fi
src="$root/src/ts-asr"
export PYTHONPATH="$src/src:$src" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$root/hub" WANDB_MODE=disabled
export MANIFEST_DIR="$root/data/manifests" MANIFEST_DIR_DIAR="$root/data/manifests-diar" EXPERIMENT_PATH="$out" MUSAN_ROOT="$root/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cd "$out"
"$root/env/dicow-paper/bin/python" "$src/src/main.py" "+decode=$config" \
 "model.whisper_model=$root/models/dicow" "data.dev_cutsets=[$ref]" "data.eval_cutsets=[$ref]" \
 "training.save_visualizations=false" "training.do_train=false" "training.decode_only=true" "${extra[@]}"
