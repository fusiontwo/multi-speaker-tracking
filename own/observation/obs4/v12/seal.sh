#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
sha256sum -c v12/configs/plan.sha256
test -s v12/logs/full73.json
if [[ ! -f v12/configs/frozen.sha256 ]];then
 sha256sum v12/configs/{plan.sha256,posterior.json} v12/{model,infer,fit,dataset,spatial,acquire}.py v12/uma/{ref_valid,lexical_valid}.npz $(find v12/ckpt -name '*.pt' ! -name 'resume*'|sort)>v12/configs/frozen.sha256
fi
sha256sum -c v12/configs/frozen.sha256
