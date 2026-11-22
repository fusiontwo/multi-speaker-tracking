#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -m pytest -q tests/test_spatialnet_continuous.py \
    tests/test_libricss_original_asr.py \
    tests/test_validation_contract.py \
    tests/test_guarded_resume.py
