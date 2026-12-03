#!/bin/bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$out/../../.." && pwd)
r="$base/.artifacts"
cd "$out"
exec >> "$out/decode.log" 2>&1
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export MANIFEST_DIR="$out" MUSAN_ROOT="$out" EXPERIMENT_PATH="$out" HF_HOME="$out/cache/hf" XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache/mpl" TMPDIR="$out/tmp"
mkdir -p "$TMPDIR" "$out/cache" "$out/source"
cp -R "$r/src/dixtral/src" "$r/src/dixtral/configs" "$out/source/"
patch --silent -p1 -d "$out/source" < "$base/patches/dixtral-cpu-stno-precision.patch"
patch --silent -p1 -d "$out/source" < "$base/patches/dixtral-cpu-eval-load.patch"
export PYTHONPATH="$out/source:$out/source/src"
exec "$r/env/dixtral-independent/bin/python" -u "$out/observe.py" "$out/source/src/main.py" +decode=qa_ft "model.dixtral_base_model=$r/models/dixtral" model.dixtral_load_fddt_from=null +model.skip_reinit=true "data.dev_cutsets=[$out/native.jsonl.gz]" "data.eval_cutsets=[$out/native.jsonl.gz,$out/turn.jsonl.gz,$out/word.jsonl.gz]" ++data.merge_eval_cutsets=false training.save_visualizations=false '+training.report_to=[]' +training.use_cpu=true training.dataloader_num_workers=0 ++training.dataloader_prefetch_factor=null ++training.dataloader_persistent_workers=false training.generation_max_length=96 "training.output_dir=$out/decode" "hydra.run.dir=$out/hydra"
