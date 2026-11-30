#!/usr/bin/env bash
# PHASE 4 item 4 (PROTOCOL.md "Registered 2026-11-30 22:15 KST"): copy-installed LS-EEND environment.
# Same locks as env/lseend (A): locks/environments/lseend.txt (65 distributions, Python 3.10.22) and the Lightning overlay
# locks/lseend-lightning-overlay.txt, installed the way recipes/frozen_environment.sh and README.md:208 install them
# (torch +cpu builds from the PyTorch CPU index, everything else --no-deps from PyPI; overlay = --no-deps --target).
# Differences, all for file independence: UV_LINK_MODE=copy (A and B used hardlink), --offline (uv cache only), and a
# copied base interpreter (cp without hard-link preservation) inside the environment instead of the shared uv CPython.
# Writes only the new environment and its build log folder; refuses to run if either exists.
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "$base/.artifacts")
env=$root/env/lseend-copyinstall-20261130
logdir=$root/outputs/lseend-research-20261130/env-build
uv=$root/tools/bin/uv
source_python=$(realpath /home/yereum/.local/share/uv/python/cpython-3.10.22-linux-x86_64-gnu)
if [[ -e "$env" || -e "$logdir" ]]; then echo "refusing: $env or $logdir exists" >&2; exit 2; fi
mkdir -p "$logdir"
exec > >(tee -a "$logdir/build.log") 2>&1
echo "# start $(date --iso-8601=seconds)"
df -B1 --output=avail,size,target "$root/env/" | tee "$logdir/disk-before.txt"
avail=$(df -B1 --output=avail "$root/env/" | tail -1 | tr -d ' ')
(( avail > 20*1024*1024*1024 )) || { echo "less than 20 GiB free" >&2; exit 3; }
"$uv" --version
export UV_LINK_MODE=copy UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never UV_NO_CONFIG=1
unset UV_INDEX_URL UV_EXTRA_INDEX_URL PIP_INDEX_URL HTTPS_PROXY HTTP_PROXY https_proxy http_proxy || true

mkdir "$env"
# Base interpreter: byte copy of the uv-managed CPython 3.10.22 that A and B share; symlinks kept as symlinks, no hard links.
mkdir "$env/base-python"
cp -R --no-dereference --preserve=mode,timestamps "$source_python" "$env/base-python/"
interpreter=$env/base-python/$(basename "$source_python")/bin/python3.10
"$interpreter" -c 'import sys; print(sys.version)'
"$uv" venv --allow-existing --python "$interpreter" "$env"

lock=$base/locks/environments/lseend.txt
overlay_lock=$base/locks/lseend-lightning-overlay.txt
grep -E '^(torch|torchaudio)==[^ ]+\+cpu$' "$lock" > "$logdir/lock-cpu.txt"
grep -v '^#' "$lock" | grep -v -F -x -f "$logdir/lock-cpu.txt" > "$logdir/lock-pypi.txt"
sha256sum "$lock" "$overlay_lock" "$logdir/lock-cpu.txt" "$logdir/lock-pypi.txt" | tee "$logdir/lock-sha256.txt"

"$uv" pip install --offline --link-mode copy --python "$env/bin/python" --no-deps \
    --index-url https://download.pytorch.org/whl/cpu -r "$logdir/lock-cpu.txt"
"$uv" pip install --offline --link-mode copy --python "$env/bin/python" --no-deps -r "$logdir/lock-pypi.txt"
"$uv" pip install --offline --link-mode copy --python "$env/bin/python" --no-deps \
    --target "$env/lightning-overlay" -r "$overlay_lock"

"$uv" pip freeze --python "$env/bin/python" > "$logdir/freeze-site.txt"
"$uv" pip freeze --python "$env/bin/python" --path "$env/lightning-overlay" > "$logdir/freeze-overlay.txt"
"$uv" pip check --python "$env/bin/python" > "$logdir/pip-check-site.txt" 2>&1 || true
df -B1 --output=avail,size,target "$root/env/" | tee "$logdir/disk-after.txt"
du -sb "$env" | tee "$logdir/env-size.txt"
echo "# end $(date --iso-8601=seconds)"
