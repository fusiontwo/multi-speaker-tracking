import numpy as np
import pytest


def test_coordinates_follow_the_microphone_of_every_flattened_patch():
    pytest.importorskip("flax")
    from baselines.phasecoder.frame_major import microphone_tokens
    geometry=np.array([[[2., 5.], [7., 11.], [13., 17.]]])
    tokens=np.asarray(microphone_tokens(geometry,4))
    for t in range(4):
        for c in range(3):
            np.testing.assert_array_equal(tokens[0,t*3+c],geometry[0,c])
