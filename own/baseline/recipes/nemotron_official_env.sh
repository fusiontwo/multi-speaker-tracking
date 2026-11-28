#!/usr/bin/env bash
# Finish one official NeMo stack (CPU and network only, no GPU):
#   bash finish_official_env.sh cu13|cu12
# 1. frozen sync from copies of the pinned pyproject.toml/uv.lock (extras asr + cuXX, project not installed)
# 2. install nemo-toolkit (no deps) built from a clean scratch checkout of the pinned commit
# 3. verify the installed nemo package is byte-identical to .artifacts/src/nemotron/nemo
# 4. write <env>/freeze.txt and <env>/env_check_cpu.json
# Nothing is written into .artifacts/src/nemotron. Safe to rerun.
set -euo pipefail
X="$1"
case "$X" in cu13|cu12) ;; *) echo "usage: $0 cu13|cu12" >&2; exit 2;; esac
S=/tmp/claude-1000/-home-yereum-proj-multi-speaker-own-baseline/e73bd070-ac96-4405-9d8b-7a8e15bc06fd/scratchpad/nemotron
R=/home/yereum/speech-official-XyMSS1
UV=$R/tools/bin/uv
ENV=$R/env/nemotron-official-$X
PY=$ENV/bin/python
SRC=$R/src/nemotron
export UV_NO_PROGRESS=1 UV_HTTP_TIMEOUT=300 UV_LOCK_TIMEOUT=3600
# Downloads go through the coordinator's local CONNECT proxy (Wi-Fi interface) when it is listening;
# set NEMO_NO_PROXY=1 to use the wired link instead. TLS is end to end and uv checks the lock's wheel hashes.
if [ -z "${NEMO_NO_PROXY:-}" ] && (exec 3<>/dev/tcp/127.0.0.1/8899) 2>/dev/null; then
  export HTTPS_PROXY=http://127.0.0.1:8899 HTTP_PROXY=http://127.0.0.1:8899 ALL_PROXY=http://127.0.0.1:8899
  echo "using proxy $HTTPS_PROXY"
fi

echo "[$(date +%T)] sync $X"
mkdir -p "$S/lockproj"
for f in pyproject.toml uv.lock; do cmp -s "$SRC/$f" "$S/lockproj/$f" || cp "$SRC/$f" "$S/lockproj/$f"; done
( cd "$S/lockproj" && UV_PROJECT_ENVIRONMENT="$ENV" "$UV" sync --frozen --no-install-project --inexact \
    --extra asr --extra "$X" --python /home/yereum/miniconda3/bin/python3.13 )

echo "[$(date +%T)] nemo-toolkit"
if ! "$UV" pip show --python "$PY" nemo-toolkit >/dev/null 2>&1; then
  if [ ! -d "$S/nemo-src-copy/.git" ]; then
    mkdir -p "$S/nemo-src-copy"
    cp -a "$SRC/.git" "$S/nemo-src-copy/.git"
    git -C "$S/nemo-src-copy" checkout -f -q HEAD -- .
  fi
  test "$(git -C "$S/nemo-src-copy" rev-parse HEAD)" = 9b3fd8024303b2605990f4d07b86a43c204e32bb
  "$UV" pip install --python "$PY" --no-deps --no-build-isolation "$S/nemo-src-copy" \
    || "$UV" pip install --python "$PY" --no-deps "$S/nemo-src-copy"
fi

echo "[$(date +%T)] verify installed nemo against the pinned source"
"$PY" -I -B - <<EOF
import hashlib, sysconfig
from pathlib import Path
src = Path('$SRC/nemo'); inst = Path(sysconfig.get_paths()['purelib']) / 'nemo'
def tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
a, b = tree(src), tree(inst)
missing = sorted(k for k in a if k not in b and not k.endswith('README.md'))
extra = sorted(set(b) - set(a)); diff = sorted(k for k in b if k in a and a[k] != b[k])
print('installed nemo files', len(b), 'missing', len(missing), 'extra', len(extra), 'different', len(diff))
assert not missing and not extra and not diff, (missing[:5], extra[:5], diff[:5])
EOF

echo "[$(date +%T)] freeze"
"$UV" pip freeze --python "$PY" > "$ENV/freeze.txt.pending"
mv "$ENV/freeze.txt.pending" "$ENV/freeze.txt"
wc -l "$ENV/freeze.txt"

echo "[$(date +%T)] CPU import and checkpoint load"
unset HTTPS_PROXY HTTP_PROXY ALL_PROXY
( cd "$S" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
    "$PY" env_check.py cpu "$ENV/env_check_cpu.json" | tail -1 | cut -c1-1500 )
echo "[$(date +%T)] done $X"
