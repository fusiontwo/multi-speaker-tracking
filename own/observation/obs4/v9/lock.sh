#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
sha256sum -c v9/configs/{split,grow,shift}.sha256
test -f v9/ckpt/all73.pt
test -f v9/ckpt/attn.pt
test -f v9/ckpt/route73.pt
if test -f v9/configs/frozen.sha256;then sha256sum -c v9/configs/frozen.sha256;else
sha256sum v9/configs/{protocol.md,control.json,split.sha256,grow.sha256,shift.sha256} v9/{fit,model,features,attention}.py $(find v9/ckpt -name '*.pt' ! -name 'last_*'|sort) > v9/configs/frozen.sha256
fi
