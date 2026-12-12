#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "$base/.artifacts")
overlay="$root/env/moss-july-overlay"
requirements=$(mktemp)
trap 'rm -f "$requirements"' EXIT
python3 - "$base/locks/moss-july-runtime.json" > "$requirements" <<'PY'
import json
from pathlib import Path
import sys
for wheel in json.loads(Path(sys.argv[1]).read_text())['wheels']:
    print(f"{wheel['name']} @ {wheel['url']} --hash=sha256:{wheel['sha256']}")
PY
"$root/tools/bin/uv" pip install --no-deps --no-cache --require-hashes \
    --python "$root/env/moss/bin/python" --target "$overlay" -r "$requirements"
HF_HUB_OFFLINE=1 PYTHONPATH="$overlay" "$root/env/moss/bin/python" \
    "$base/tools/probe_moss_generation.py" "${1:?supply the output JSON path}"
