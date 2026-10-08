#!/usr/bin/env bash
set -euo pipefail
workflow_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$workflow_root"
python3 -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
if [[ ! -x .workflow-venv/bin/python ]]; then
  python3 -m venv .workflow-venv
fi
.workflow-venv/bin/python -m pip install -r requirements-workflow.txt
storage_path="${1:-${XDG_DATA_HOME:-$HOME/.local/share}/experiment-store/multi-speaker-workspace}"
bash scripts/exp init --storage "$storage_path"
