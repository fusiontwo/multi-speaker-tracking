#!/bin/bash
set -euo pipefail
d=audit/completion-20261203/phasecoder/replay
while [[ ! -s "$d/complete.json" ]]; do
    systemctl --user is-active --quiet phasecoder-bound-collapse-replay-1203 || exit 1
    sleep 30
done
events=$(python3 -IB - "$d" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1])
done=json.loads((p/'complete.json').read_bytes())
pointer=p/'first-events.json'
assert done['step']==16000 and done['events']==(json.loads(pointer.read_bytes()) if pointer.exists() else {})
seen=set()
for name in ('first_constant','first_plus50'):
    folder=done['events'].get(name)
    if folder is None or folder in seen:
        continue
    seen.add(folder)
    info=json.loads((p/folder/'event.json').read_bytes())
    source=p/folder/'last-minibatch.npz'
    assert info['files'][source.name]==hashlib.sha256(source.read_bytes()).hexdigest()
    print(name)
PY
)
for event in $events; do
    taskset -c 4 timeout 180 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        .artifacts/env/phasecoder-gpu/bin/python -IB "$d/batches/inspect_batch.py" --event "$event"
done
