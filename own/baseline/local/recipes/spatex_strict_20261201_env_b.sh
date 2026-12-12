#!/usr/bin/env bash
# SPATEX Strict attempt 2026-12-01 (PROTOCOL.md "Registered 2026-12-01 03:01 KST"): installation B = a new copy-installed GPU
# environment from the same lock as installation A (env/spatex-gpu): locks/environments/spatex-gpu.txt (Python 3.12.3,
# 50 distributions; equal to A's uv pip freeze). A was made by recipes/frozen_environment.sh (uv 0.13.10, default PyPI
# index, --no-deps, hard links into the uv cache). Differences for file independence only: UV_LINK_MODE=copy and --offline
# (uv cache only; a missing package stops the build here, it is not downloaded silently). The base interpreter is the same
# system CPython 3.12.3 (/usr/bin/python3.12) that A's venv points to; it lies outside both environments.
# Writes only env/spatex-gpu-b and outputs/spatex-strict-20261201/env-b-build; never touches env/spatex-gpu.
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "$base/.artifacts")
env=$root/env/spatex-gpu-b
envA=$root/env/spatex-gpu
logdir=$root/outputs/spatex-strict-20261201/env-b-build
uv=$root/tools/bin/uv
lock=$base/locks/environments/spatex-gpu.txt
interpreter=/usr/bin/python3.12
if [[ -e "$env" || -e "$logdir" ]]; then echo "refusing: $env or $logdir exists" >&2; exit 2; fi
mkdir -p "$logdir"
exec > >(tee -a "$logdir/build.log") 2>&1
echo "# start $(date --iso-8601=seconds)"
df -B1 --output=avail,size,target "$root/env/" | tee "$logdir/disk-before.txt"
"$uv" --version | tee "$logdir/uv-version.txt"
"$interpreter" -c 'import sys; print(sys.version)' | tee "$logdir/interpreter.txt"
readlink -f "$envA/bin/python" | tee -a "$logdir/interpreter.txt"
sha256sum "$lock" | tee "$logdir/lock-sha256.txt"
export UV_LINK_MODE=copy UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never UV_NO_CONFIG=1 UV_CONCURRENT_INSTALLS=2 UV_CONCURRENT_BUILDS=1
unset UV_INDEX_URL UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX PIP_INDEX_URL HTTPS_PROXY HTTP_PROXY https_proxy http_proxy || true
# A's freeze before (A is only read).
"$uv" pip freeze --python "$envA/bin/python" > "$logdir/freeze-A-before.txt"
"$uv" venv --python "$interpreter" "$env"
nice -n 10 "$uv" pip install --offline --link-mode copy --no-deps --python "$env/bin/python" -r "$lock"
"$uv" pip freeze --python "$env/bin/python" > "$logdir/freeze-B.txt"
"$uv" pip freeze --python "$envA/bin/python" > "$logdir/freeze-A-after.txt"
"$uv" pip check --python "$env/bin/python" > "$logdir/pip-check-B.txt" 2>&1 || true
cmp "$logdir/freeze-A-before.txt" "$logdir/freeze-A-after.txt"
diff <(grep -v '^#' "$lock") "$logdir/freeze-B.txt" > "$logdir/freeze-B-vs-lock.diff" && echo "freeze B equals the lock" || echo "freeze B differs from the lock (see diff)"
df -B1 --output=avail,size,target "$root/env/" | tee "$logdir/disk-after.txt"
du -sb "$env" | tee "$logdir/env-size.txt"
echo "# end $(date --iso-8601=seconds)"
