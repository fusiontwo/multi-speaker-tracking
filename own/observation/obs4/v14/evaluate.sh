#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
sha256sum --quiet --check v14/configs/{plan,frozen}.sha256
for i in {01..09};do
  for part in ac pc;do
    until [[ -s v14/cache/ov30_${i}_${part}.npz ]];do sleep 5;done
  done
done
python -u v14/extract.py features
python -u v14/infer.py ov30
python -u v14/score.py ov30
