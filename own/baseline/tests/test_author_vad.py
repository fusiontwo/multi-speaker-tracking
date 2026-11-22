import numpy as np
import pytest
from baselines.mca_dcf_ds.author_vad import detect, vad_to_points, prepare_window


def test_matlab_strict_threshold_and_low_frequency_bins():
    assert not detect(np.full((200,100),.2))[0].any()
    mask=np.zeros((200,100));mask[62,:]=1
    mask[:12,:]=1  # 13 > .2*(63-1); only low-band criterion passes.
    assert detect(mask)[0].all()
    assert not detect(np.r_[np.ones((12,100)),np.zeros((188,100))])[0].any()


def test_vad_duration_and_author_single_window_truncation():
    np.testing.assert_allclose(vad_to_points(np.ones(100,bool)),[[0,1.62]])
    rng=np.random.default_rng(1)
    mask=rng.random((3,5628,200))
    current,tail,count=prepare_window(mask,0,1,None)
    assert current.shape==(3,2813,200) and tail.shape==(3,2813,200) and count==0


def test_author_final_window_not_averaged():
    rng=np.random.default_rng(2);mask=rng.random((3,3000,200))
    current,tail,_=prepare_window(mask,1,2,np.ones((3,2813,200)))
    np.testing.assert_array_equal(current,mask)
    assert tail is None
    with pytest.raises(ValueError,match='identical'):
        prepare_window(mask,1,3,np.zeros((3,2812,200)))
