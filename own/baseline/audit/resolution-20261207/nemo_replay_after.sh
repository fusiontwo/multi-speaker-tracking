#!/bin/bash
set -euo pipefail
while systemctl --user is-active --quiet baseline-dec05-nemo6.service; do sleep 15; done
if [[ ! -s audit/resolution-20261207/nemo-second/comparison.json ]]; then
  export BASELINE_SINGLE_WINDOW=1
  BASELINE_CUTOFF=$(date --iso-8601=seconds -d '+181 minutes')
  export BASELINE_CUTOFF
  python3 -IB audit/run-20261205/start_worker.py nemo6 9 12 11.5 36 24 10800 gpu bash audit/resolution-20261207/nemo_second.sh
fi
