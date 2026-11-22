#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -m pytest -q tests/test_beyond_der_model.py \
    tests/test_losses.py \
    tests/test_beyond_der_checkpoint_retention.py \
    tests/test_beyond_pretraining_schedule.py \
    tests/test_eend_shared_silence.py \
    tests/test_existence_calibration.py tests/test_beyond_der_missed_speakers.py
