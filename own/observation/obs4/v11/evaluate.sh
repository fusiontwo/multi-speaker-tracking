#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source env.sh
sha256sum -c v11/configs/{plan,scoring,archived,fresh}.sha256
sha256sum -c v11/ami/SHA256SUMS
python -u v11/ami_cache.py combine
python -u v11/decide.py ami fresh
python -u v9/score.py v11 ami fresh
