#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -m pytest -q tests/test_raise.py \
    tests/test_raise_candidate_structure.py \
    tests/test_raise_durable.py \
    tests/test_mmar_plan.py \
    tests/test_mmau_analysis.py
