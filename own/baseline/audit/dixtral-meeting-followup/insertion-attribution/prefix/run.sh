#!/bin/bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
parent=$(dirname "$out")
base=$(cd "$out/../../../.." && pwd)
cd "$out"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export EXPERIMENT_PATH="$out" MANIFEST_DIR="$parent" MUSAN_ROOT="$out" HF_HOME="$parent/cache/hf" XDG_CACHE_HOME="$parent/cache" TMPDIR="$parent/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled HYDRA_FULL_ERROR=1
export PYTHONPATH="$parent/source:$parent/source/src"
exec "$base/.artifacts/env/dixtral-independent/bin/python" -u "$out/observe.py" "$parent/source/src/main.py" +decode=qa_ft "model.dixtral_base_model=$base/.artifacts/models/dixtral" model.dixtral_load_fddt_from=null +model.skip_reinit=true "data.dev_cutsets=[$parent/plaza.jsonl.gz]" "data.eval_cutsets=[$parent/plaza.jsonl.gz]" ++data.merge_eval_cutsets=false training.per_device_eval_batch_size=1 training.save_visualizations=false '+training.report_to=[]' +training.use_cpu=true training.dataloader_num_workers=0 ++training.dataloader_prefetch_factor=null ++training.dataloader_persistent_workers=false training.generation_max_length=96 "training.output_dir=$out/decode" "hydra.run.dir=$out/hydra" > "$out/decode.log" 2>&1
