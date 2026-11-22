import numpy as np
from experiments.channel_quality_replay import energy_contrast


def test_energy_proxy_gain_invariance_and_missing_channel_rejection():
    import pytest
    rng=np.random.default_rng(22)
    x=rng.normal(0,.001,(160000,7)).astype(np.float32)
    x[80000:,1]*=10
    a=energy_contrast(x,16000);b=energy_contrast(x*2,16000)
    np.testing.assert_allclose(a['channel_energy_contrast_db'],b['channel_energy_contrast_db'],atol=1e-5)
    assert a['choice']=='channel2' and a['channel_energy_contrast_db'][1]>15
    with pytest.raises(ValueError):energy_contrast(x[:,:1],16000)
