import numpy as np
import pytest
from experiments.nsd_real_diagnostic import overlap_mean


def test_global_identity_stitch_and_last_window():
    # Distinct global speaker tracks must retain identity through overlap.
    windows=np.array([[[.1,.2,.3],[.9,.8,.7]],[[.5,.6,.7],[.1,.2,.3]]])
    mean,counts=overlap_mean(windows,[0,2],5)
    np.testing.assert_allclose(mean,[[.1,.2,.4,.6,.7],[.9,.8,.4,.2,.3]])
    np.testing.assert_array_equal(counts,[1,1,2,1,1])
    with pytest.raises(ValueError,match='Uncovered'):
        overlap_mean(windows,[0,4],7)
    with pytest.raises(ValueError,match='probabilities'):
        overlap_mean(windows*3,[0,2],5)
