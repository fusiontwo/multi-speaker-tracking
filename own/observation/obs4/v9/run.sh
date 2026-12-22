#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export THREADS=2
source env.sh
sha256sum -c v9/configs/{split,grow}.sha256
python v9/cache.py train dev crop synth grow
for i in {1..100}; do
 if [[ $(find v9/cache -name 'grow_*_ac.npz'|wc -l) -eq 67 ]];then break; fi
 sleep 3
done
python v9/cache.py grow
python v9/fit.py grow all13 fold0 fold1 route acoustic13 raw13 no_memory13 no_phase13 no_hidden13 memory13 posterior13 all42 all73
