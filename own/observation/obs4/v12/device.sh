#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export WORKERS=2 NEMO_GPU=0 DEVICE=cuda
for job in "$@";do
  case "$job" in
    css|holdout) args=(v12/acquire.py "$job");;
    uma) args=(v12/uma_ac.py);;
    ov30) args=(v14/extract.py ac);;
    clock12) args=(v12/live.py cuda v13 v12);;
    clock14) args=(v14/live.py cuda v14);;
    *) exit 2;;
  esac
  status=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)
  if [[ -n "$status" ]];then echo "Device busy $status" >&2; exit 3;fi
  nice -n 10 models/nemo.sh "${args[@]}"
done
