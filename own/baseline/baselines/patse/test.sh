#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -m pytest -q tests/test_losses.py \
    tests/test_patse_model.py \
    tests/test_patse_session_inference.py \
    tests/test_patse_supervision.py \
    tests/test_replay_geometric_scoring.py \
    tests/test_replay_steering_choice.py \
    tests/test_replay_word_bounds.py
