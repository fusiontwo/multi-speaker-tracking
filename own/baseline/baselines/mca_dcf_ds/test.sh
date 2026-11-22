#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv/bin/python -m pytest -q tests/test_mca_spatial_clustering.py \
    tests/test_losses.py \
    tests/test_nsd_real.py \
    tests/test_author_vad.py \
    tests/test_initial_clustering.py \
    tests/test_mca_adaptation_prior.py \
    tests/test_mca_adaptation_data.py \
    tests/test_mca_teacher_windows.py \
    tests/test_mca_kd_adaptation.py \
    tests/test_nsd_initialized_spatial.py \
    tests/test_mca_channel_fusion.py \
    tests/test_mca_author_mvdr.py \
    tests/test_mca_paper_objective.py \
    tests/test_mca_joint_consistency.py \
    tests/test_mca_separated_waveform.py \
    tests/test_notsofar_native_source.py \
    tests/test_notsofar_native_actions.py \
    tests/test_adaptation_training_contract.py \
    tests/test_spatial_streaming.py
