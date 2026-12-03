#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model=Qwen/Qwen3-4B-Instruct-2507
rev=cdbee75f17c01a7cc42f958dc650907174af0554
mkdir -p checkpoint
opts=()
if [[ -n "${DOWNLOAD_INTERFACE:-}" ]]; then opts+=(--interface "$DOWNLOAD_INTERFACE"); fi
fetch() {
  local f=$1
  if [[ ! -f checkpoint/$f ]]; then
    curl "${opts[@]}" -fLsS -C - --retry 4 -o "checkpoint/$f.part" "https://huggingface.co/$model/resolve/$rev/$f?download=true"
    mv "checkpoint/$f.part" "checkpoint/$f"
  fi
}
pids=()
for f in config.json generation_config.json merges.txt model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json model-0000{1,2,3}-of-00003.safetensors; do
  fetch "$f" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
(cd checkpoint && sha256sum -c ../configs/weights.sha256)
