#!/bin/bash
set -euo pipefail
base=$(pwd -P)
src=$base/audit/completion-20261203/spatex/equal
if [[ -s "$src/block-results.path" ]]; then
    stage=$(cat "$src/block-results.path")
else
    stage=$(mktemp -d /dev/shm/fixed4-blocks-XXXXXXXX)
    echo "$stage" > "$src/block-results.path"
fi
[[ $(stat -c %a "$stage") == 700 && $(stat -f -c %T "$stage") == tmpfs ]]
mkdir -p "$stage/block-results" "$stage/cache" "$src/block-results"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 TORIO_USE_FFMPEG_VERSION=5
export TMPDIR=/tmp/cache XDG_CACHE_HOME=/tmp/cache OMP_PLACES=cores
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=1 DNNL_PRIMITIVE_CACHE_CAPACITY=1 MALLOC_ARENA_MAX=2
taskset -c 0,1 bwrap --die-with-parent --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp \
    --bind "$stage/cache" /tmp/cache --bind "$stage/block-results" "$src/block-results" --chdir "$base" \
    "$base/.artifacts/env/spatex-train-gpu/bin/python" -IB "$src/blocks.py"
python3 -IB - "$stage/block-results" "$src/block-results" <<'PY'
import hashlib,json,os,sys,tempfile
from pathlib import Path
source,target=map(Path,sys.argv[1:])
names=[f'{arm}-{i:02d}.json' for arm in ('85.pt','corrected') for i in range(16)]+['summary.json']
assert {p.name for p in source.glob('*.json')}==set(names)
assert sum((source/n).stat().st_size for n in names)<600000
r=json.loads((source/'summary.json').read_bytes())
assert r['groups']['85.pt']['joint']==14 and r['groups']['corrected']['joint']==2
assert r['observer_sha256']==hashlib.sha256((target.parent/'blocks.py').read_bytes()).hexdigest()
for name in names:
    data=(source/name).read_bytes()
    with tempfile.NamedTemporaryFile(dir=target) as f:
        f.write(data);f.flush();os.fsync(f.fileno())
        try:
            os.link(f.name,target/name)
        except FileExistsError:
            assert (target/name).read_bytes()==data
PY
