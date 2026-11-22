import numpy as np
from experiments.notsofar_adapted_separation import invert_interior


def test_multistream_unpadded_reconstruction_preserves_source_clock():
    x=np.random.default_rng(3).normal(size=(2,48000))
    frames=np.lib.stride_tricks.sliding_window_view(x,1024,axis=1)[:,::256,:]
    z=np.fft.rfft(frames*np.hanning(1025)[:-1],axis=-1).transpose(0,2,1)
    actual=invert_interior(z,1024,256)
    np.testing.assert_allclose(actual,x[:,1024:1024+actual.shape[1]],atol=1e-10)
