import numpy as np
import pytest
from evaluation.phasecoder_transfer import common_gain, score


def test_common_gain_preserves_channel_ratios_and_silence():
    x = np.array([[[.1, -.2], [.2, -.4], [0., 0.]]], dtype=np.float32)
    g, peak = common_gain(x, .9)
    assert peak == float(np.max(np.abs(x)))
    np.testing.assert_allclose(x*g, x/peak*.9)
    np.testing.assert_allclose((x*g)[..., 1], -2*(x*g)[..., 0])
    assert common_gain(np.zeros_like(x), .9) == (1., 0.)
    with pytest.raises(ValueError):
        common_gain(x*np.nan, .9)


def test_signed_endpoint_wrap_and_one_source_limit():
    sources = [dict(speaker='a', activity_fraction=1., azimuth_degrees=179.),
               dict(speaker='b', activity_fraction=1., azimuth_degrees=181.)]
    for k in [0, 36]:
        r = score(dict(sources=sources, azimuth_bin=k))
        assert r['correct_at_10'] and r['source_true_positives'] == 1
        assert r['active_source_count'] == 2 and r['nearest_error_degrees'] == 1
    r = score(dict(sources=sources, azimuth_bin=37))
    assert not r['correct_at_10'] and r['penalized_error_degrees'] == 180
    assert r['nearest_error_degrees'] is None


def test_false_detection_and_vad_boundaries():
    s = [dict(speaker='a', activity_fraction=.49, azimuth_degrees=0.)]
    assert score(dict(sources=s, azimuth_bin=18))['false_detection_on_silence']
    assert score(dict(sources=s, azimuth_bin=18), majority=False)['correct_at_10']
    s[0]['activity_fraction'] = .5
    assert score(dict(sources=s, azimuth_bin=18))['correct_at_10']
    assert not score(dict(sources=[], azimuth_bin=37))['false_detection_on_silence']
