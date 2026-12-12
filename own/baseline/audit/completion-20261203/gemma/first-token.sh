#!/bin/bash
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/gemma
while [[ ! -s "$src/g3-verdict.json" ]] || ! awk '/MemAvailable/{exit !($2>=20*1024*1024)}' /proc/meminfo; do sleep 30; done
python3 -IB - "$src/g3-verdict.json" <<'PY' || exit 0
import json,sys
sys.exit(int(json.load(open(sys.argv[1]))['all_eight_expected_changes']))
PY
stage=$(mktemp -d /dev/shm/e4b-answer-token-XXXXXXXX)
echo "$stage" > "$src/first-token.path"
mkdir -p "$stage/cache"
export CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp/job/cache XDG_CACHE_HOME=/tmp/job/cache
taskset -c 6,7 bwrap --die-with-parent --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp \
    --bind "$stage" /tmp/job --chdir "$base" "$base/.artifacts/env/dixtral-gpu/bin/python" -IB "$src/first_token.py" /tmp/job/answers
python3 -IB - "$stage/answers/summary.json" "$src/first-token.json" <<'PY'
import hashlib,json,os,sys,tempfile
from pathlib import Path
src,target=map(Path,sys.argv[1:])
data=src.read_bytes();r=json.loads(data)
assert len(data)<100000 and len(r['cases'])==8 and r['free_generation_verdict_sha256']==hashlib.sha256((target.parent/'g3-verdict.json').read_bytes()).hexdigest()
with tempfile.NamedTemporaryFile(dir=target.parent) as f:
    f.write(data);f.flush();os.fsync(f.fileno())
    try:os.link(f.name,target)
    except FileExistsError:assert target.read_bytes()==data
PY
