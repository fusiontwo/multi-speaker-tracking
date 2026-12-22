#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export THREADS=1
source env.sh
sha256sum -c configs/locked.sha256
mapfile -t names < <(python -c 'from data.scenes import manifest; [print(r["id"]) for r in manifest("real","test")]')
test "${#names[@]}" -eq 20
for k in "${names[@]}"; do
 for f in ac array choices; do
  if [[ ! -s results/raw/${f}_$k.npz ]];then echo "missing ${f}_$k" >&2;exit 2;fi
 done
done
for k in "${names[@]}"; do
 if [[ ! -s results/raw/evidence_$k.npz ]]; then python inference/replay.py "$k"; fi
done
python evaluation/score.py aishell_full
python evaluation/aggregate.py aishell_full
python evaluation/diagnostics.py aishell_full
