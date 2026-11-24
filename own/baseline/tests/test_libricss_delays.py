import numpy as np
import pytest

from evaluation.rebuild.libricss_delays import estimate_delays


def test_estimated_delay_sign_and_reference():
    rng = np.random.default_rng(32)
    source = rng.normal(size=32000)
    delays = [0, 1, 2, -2, -1, 3, -3]
    mix = np.stack([np.roll(source, d) for d in delays], axis=-1)
    frames = 1 + (len(mix) - 1024) // 256
    active = np.ones((1, frames), bool)
    recovered, support = estimate_delays(mix, active)
    np.testing.assert_array_equal(recovered[0], delays[1:])
    assert support[0] > 0
    with pytest.raises(ValueError, match="solo support"):
        estimate_delays(mix, np.tile(active, (2, 1)))
