#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd -- "$ASL_ROOT"
exec .venv/bin/python -u scripts/run_queue.py --queue "$ASL_ROOT/configs/recovery_queue.json" --output results/recovery_20261116 >> logs/recovery_runner.log 2>&1
