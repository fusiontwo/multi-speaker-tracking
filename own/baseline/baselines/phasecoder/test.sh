#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -m pytest -q tests/test_locata.py \
    tests/test_phasecoder_transfer.py \
    tests/test_transfer_attribution.py
