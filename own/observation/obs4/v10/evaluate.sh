#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source env.sh
sha256sum -c v10/configs/plan.sha256
sha256sum -c v9/configs/frozen.sha256
for tag in all13 all42 all73 route13 route42 route73 fold0 fold1 raw13 acoustic13 no_phase13 no_hidden13 no_memory13;do test -s v10/logs/$tag.json && test -s v10/ckpt/$tag.pt || exit 1;done
if [[ ! -f v10/configs/frozen.sha256 ]];then
sha256sum v10/configs/plan.sha256 v9/{predict,score}.py $(find v10/ckpt -name '*.pt' ! -name 'last_*' |sort)> v10/configs/frozen.sha256
fi
sha256sum -c v10/configs/frozen.sha256
python -u v9/predict.py v10 test crop n01 shift aishell
python -u v9/score.py v10 test crop n01 shift aishell
