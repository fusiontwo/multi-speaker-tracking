#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
exec .venv/bin/python -u scripts/run_queue.py --queue configs/completion_queue.json --output results/completion_20261116 >>logs/completion_runner.log 2>&1
