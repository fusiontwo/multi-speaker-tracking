#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -m pytest -q tests/test_arraydps_paper.py \
    tests/test_arraydps_selection.py \
    tests/test_locata_recovery_alignment.py
