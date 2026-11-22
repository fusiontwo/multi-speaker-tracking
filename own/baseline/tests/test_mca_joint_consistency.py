import numpy as np
import pytest

from experiments.mca_joint_features import intervals, pcm16
from experiments.notsofar_available_streams import features
from experiments.notsofar_wearer_reference import peak_correlations


def test_native_intervals_and_quantization_preserve_sample_clock():
    active = np.array([True, True, False, False, True])
    assert intervals(active) == [(0, 2), (4, 5)]
    wave = np.array([-1, -0.5, 0, 1 / 32768, 32767 / 32768])
    restored, error = pcm16(wave)
    np.testing.assert_array_equal(restored, wave)
    assert error == 0
    with pytest.raises(ValueError):
        pcm16(np.array([1.0]))


def test_silent_competitor_preserves_eligible_acoustic_features():
    chosen = np.array([-1., 0., 1., 0.])
    competing = np.array([0., -1., 0., 1.])
    silent = np.zeros_like(chosen)
    raw = 2 * chosen
    reference, reason = features(np.stack([chosen, competing, raw]), 0)
    assert reason is None
    observed, reason = features(np.stack([silent, chosen, competing, raw]), 1)
    assert reason is None
    np.testing.assert_allclose(observed, reference)
    np.testing.assert_allclose(observed, [0, 1, 20 * np.log10(0.5)])
    assert features(np.stack([chosen, silent, raw]), 0)[1] == 'all competing streams silent'
    assert features(np.stack([silent, competing, raw]), 0)[1] == 'selected stream silent'
    assert features(np.stack([chosen, competing, silent]), 0)[1] == 'raw microphone silent'


def test_wearer_correlation_handles_clock_lag_polarity_gain_and_silence():
    rng = np.random.default_rng(75)
    source = rng.normal(size=960)
    query = -2 * source[211:731] + 4
    refs = np.stack([source, rng.normal(size=960), np.zeros(960)])
    peaks = peak_correlations(query, refs)
    np.testing.assert_allclose(peaks[0], 1, atol=1e-10)
    assert peaks[1] < 0.3
    assert np.isnan(peaks[2])
    assert np.isnan(peak_correlations(np.ones(520), refs)).all()


def test_long_context_averages_native_probabilities_and_preserves_gradients():
    import torch
    from baselines.mca_dcf_ds.windowed_nsd import WindowedNSD
    from baselines.mca_dcf_ds.session_nsd import window_starts

    class LocalModel(torch.nn.Module):
        def forward(self, features, embeddings, prior):
            return features + prior + features.mean(dim=-1,keepdim=True)

    model=LocalModel()
    data=torch.linspace(-4.,2.,13).view(1,1,-1).requires_grad_()
    prior=torch.zeros_like(data)
    expected=torch.zeros_like(data)
    counts=torch.zeros_like(data)
    for start in window_starts(13,6,3):
        span=slice(start,start+6)
        expected[...,span]+=model(data[...,span],None,prior[...,span]).sigmoid()
        counts[...,span]+=1
    logits=WindowedNSD(model,6,3)(data,None,prior)
    torch.testing.assert_close(logits.sigmoid(),expected/counts)
    logits.sum().backward()
    assert torch.isfinite(data.grad).all() and (data.grad>0).all()
