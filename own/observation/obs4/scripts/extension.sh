#!/bin/bash
# No implicit GPU launch. Stage commands are independent, and cache builders skip existing files.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
gpu_run(){
  if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]];then
    echo 'GPU busy, leaving cache unchanged' >&2
    exit 2
  fi
  NEMO_GPU=0 nice -n 8 models/nemo.sh "$@"
}
case "${1:-verify}" in
 verify)
  for digest in configs/locked.sha256 v9/configs/{split,grow,shift,frozen}.sha256 v10/configs/{plan,frozen}.sha256 v11/configs/{fresh,plan,scoring,archived}.sha256 v11/ami/SHA256SUMS;do sha256sum -c "$digest";done
  python v11/verify.py
  ;;
 backbones)
  gpu_run inference/acoustic.py test
  gpu_run v9/acquire.py cuda test train
  gpu_run v10/pc_partition.py cuda
  gpu_run v11/ami_cache.py ac
  ;;
 cache)
  models/nemo.sh v9/acquire.py cpu crop grow
  python v9/pc.py cpu crop grow
  python -c 'from pathlib import Path; assert all((Path("v9/cache")/("train_"+k+"_pc.npz")).exists() for k in Path("v10/configs/pc_gpu_ids.txt").read_text().split()),"run backbones first" '
  for i in 0 1 2 3;do nice -n 15 python -u v9/cpu_pc.py "$i" 4 test train & done
  wait
  python v9/cache.py train dev crop synth grow
  python v9/prepare.py n01 aishell
  models/nemo.sh v9/shift.py
  models/nemo.sh v11/fresh.py run
  python v11/ami_cache.py pc
  python v11/ami_cache.py combine
  ;;
 train)
  # Run in a separate replica if repeating training from scratch.
  if [[ ! -e v9/configs/frozen.sha256 ]];then
    bash v9/run.sh
    python v9/attention.py
  fi
  bash v9/lock.sh
  python v10/scale.py
  if [[ ! -e v11/configs/frozen.sha256 ]];then python v11/train.py;fi
  ;;
 score)
  bash scripts/score_full.sh
  bash v9/lock.sh
  python v9/predict.py v9 crop test n01 shift aishell
  python v9/score.py v9 crop test n01 shift aishell
  bash v10/evaluate.sh
  bash v11/evaluate.sh
  python v11/decide.py test n01 aishell
  python v9/score.py v11 test n01 aishell
  python v11/summary.py
  ;;
 gpu-live) gpu_run v11/accelerated.py v11 baseline v10 ;;
 cpu-live) taskset -c 4,5 models/nemo.sh v11/live.py v9 v11 ;;
 cpu-quant) taskset -c 4,5 models/nemo.sh v11/quant.py ;;
 cold) python v11/cold.py ;;
 tables) python v11/summary.py ;;
 *) echo "unknown stage $1" >&2;exit 2;;
esac
