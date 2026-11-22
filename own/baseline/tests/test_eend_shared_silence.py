import numpy as np
from baselines.beyond_der.simulated_pretraining import RATE,clipped_silence


def test_only_shared_silence_changes():
    r=RATE
    spans=[(7*r,9*r),(8*r,10*r),(12*r,13*r),(21*r,24*r)]
    cuts,clock=clipped_silence(spans,np.random.default_rng(123))
    assert len(cuts)==2
    assert r<=clock(7*r)<=5*r
    assert clock(12*r)-clock(10*r)==2*r
    assert r<=clock(21*r)-clock(13*r)<=5*r
    assert all(clock(b)-clock(a)==b-a for a,b in spans)
    assert clock(9*r)-clock(8*r)==r
