import numpy as np
import pytest
from experiments.replay_geometric_scoring import paired_scores


def test_dry_reference_registration_applies_one_clock_to_both_actions():
    rng = np.random.default_rng(2026)
    reference = rng.normal(size=64000)
    delay = 450
    observed = np.r_[np.zeros(delay), reference, np.zeros(100)]
    scores = paired_scores(reference, {'mic':observed,'same':observed.copy()}, delay)
    assert scores['mic'] == scores['same']
    assert scores['mic']['0'] == pytest.approx(1,abs=1e-5)
    assert scores['mic']['80'] < scores['mic']['0']
