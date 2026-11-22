import numpy as np
import pytest
from evaluation.existence_calibration import apply_temperature, first_stop, fit_temperature, logits, rank_targets, scores


def test_known_constant_probability_optimum():
    # All nine ranks use the same input probability. Across counts 1..8,
    # exactly half the rank events are positive, so finite bounded T saturates.
    p = np.full((8,9), .9)
    fit = fit_temperature(p, np.arange(1,9))
    assert fit['temperature'] == 20. and fit['boundary_solution']
    assert fit['dev_NLL_after'] < fit['dev_NLL_before']


def test_positive_temperature_preserves_nonmonotonic_first_stop():
    p = np.array([[1., .8, .5, .9, .1, 0., .7, .8, .4], [.7]*9])
    out = apply_temperature(p, dict(temperature=3., epsilon=1e-6))
    assert first_stop(out).tolist() == first_stop(p).tolist() == [2,9]
    assert np.isfinite(logits(p)).all()


def test_scoring_independent_known_values():
    p = np.full((1,9), .5)
    result = scores(p, [4])
    assert result['Brier'] == .25
    assert result['NLL'] == pytest.approx(np.log(2))
    assert result['ECE_equal_width_10_bins'] == pytest.approx(abs(.5-4/9))
    assert rank_targets([1,8]).sum(axis=1).tolist() == [1,8]


def test_reject_bad_inputs_and_alignment():
    for p in [np.full((1,9), np.nan), np.full((1,9), 1.1), np.ones((9,)), np.ones((0,9))]:
        with pytest.raises(ValueError): logits(p)
    for count in [[0], [9], [2.5], [np.nan]]:
        with pytest.raises(ValueError): rank_targets(count)
    with pytest.raises(ValueError): fit_temperature(np.full((2,9), .7), [3])
