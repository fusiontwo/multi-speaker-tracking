"""Regression coverage for comparison rules and the public feature interface."""
import numpy as np
import pytest
from baselines.phasecoder.extractor import PhaseCoderExtractor
from experiments.four_array_validation import estimate,libri

def test_signal_only_count_frontend():
    rng=np.random.default_rng(35)
    mixing=np.array([[1.,.1],[.3,1.],[.2,.5]])
    source=rng.normal(size=(64000,2))
    noise=rng.normal(size=(64000,3))
    for k in (0,1,2):
        x=source[:,:k]@mixing[:,:k].T+.02*noise
        count,bins=estimate(x)
        assert count==k and sum(bins)==87

def test_array_libri_crop_contains_complete_isolated_utterances():
    def turn(s,a,b):return dict(speaker=s,start=a,end=b,text='two words')
    s=dict(dataset='libricss',session='s',leakage_group='parent',recordings=[dict(recording='array')],
           utterances=[turn('A',0,3),turn('B',2,4),turn('C',3.9,5),
                       turn('D',8,9.9),turn('E',9,11)])
    c,=list(libri(s))
    assert (c['start'],c['duration'],set(c['ref']))==(8,3,{'D','E'})
    assert c['overlap_ratio']==pytest.approx(.9/3)

def test_extractor_rejects_bad_clocks_and_undefined_microphone_angles_before_inference():
    encoder=PhaseCoderExtractor.__new__(PhaseCoderExtractor)
    wave=np.zeros((4352,3),np.float32)
    xyz=[[1,0,0],[0,0,0],[-1,0,0]]
    with pytest.raises(ValueError,match='centroid'):encoder.extract(wave,16000,xyz)
    with pytest.raises(ValueError,match='16 kHz'):encoder.extract(wave,8000,xyz)
    with pytest.raises(ValueError,match='complete window'):encoder.extract(wave[:4000],16000,xyz,framing='colab')
