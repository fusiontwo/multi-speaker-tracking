#!/bin/bash
set -euo pipefail
r=audit/completion-20261203/spatex/single
py=.artifacts/env/spatex-train-gpu/bin/python
for arm in single paired corrected; do
    taskset -c 4,5 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORIO_USE_FFMPEG_VERSION=5 "$py" -IB "$r/matched.py" "$arm" one 128 --check
done
python3 - "$r" <<'PY'
from pathlib import Path
import hashlib,json,sys
p=Path(sys.argv[1])
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
tmp=p/'matched-routing.pending'
tmp.write_text(json.dumps(dict(code=h(p/'matched.py'),design=h(p/'matched-registration.md'),helper=h(p/'functional.py'),arms=['single','paired','corrected']))+'\n')
tmp.replace(p/'matched-routing.json')
PY
