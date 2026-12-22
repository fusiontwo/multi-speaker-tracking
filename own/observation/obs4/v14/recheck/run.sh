#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export THREADS=1
source env.sh
p=v14/recheck
while ! test -s v14/results/ov30/paired.csv;do sleep 4;done
sha256sum --check --quiet v14/configs/frozen.sha256 v14/ov30/SHA256SUMS
for task in exposure recount compare branches matching boundaries;do
 python "$p/$task.py" > "$p/$task.log"
done
sha256sum "$p"/*.py "$p"/run.sh "$p"/*.csv "$p"/exposure.json v14/results/ov30_*.npz v14/results/ov30/paired.csv > "$p/SHA256SUMS"
cat "$p"/compare.log
