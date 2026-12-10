#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(realpath "$base/.artifacts")
exec "${MOSS_PYTHON:-$root/env/moss/bin/python}" "$base/recipes/moss_aishell.py" "$@"
