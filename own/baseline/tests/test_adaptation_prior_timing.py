import numpy as np
import pytest
from baselines.mca_dcf_ds.adaptation_prior import combine_windows, gate_overlap, sample_times


def test_half_hop_windows_preserve_physical_time_and_average_probabilities():
    # First window has 16-unit cells, the second starts eight units later.
    w=[dict(posterior=np.array([[.1,.9,.3]]),cell_edges=np.array([0,16,32,48]),start=0,end=48),
       dict(posterior=np.array([[.5,.1,.7]]),cell_edges=np.array([8,24,40,56]),start=8,end=56)]
    edges,p,coverage=combine_windows(w,56,np.arange(0,51,10))
    mids=(edges[:-1]+edges[1:])/2
    expected=[]
    for t in mids:
        vals=[]
        if t<48:vals.append([.1,.9,.3][int(t//16)])
        if t>=8:vals.append([.5,.1,.7][int((t-8)//16)])
        expected.append(np.mean(vals))
    np.testing.assert_allclose(p[0],expected)
    assert coverage[(mids>=8)&(mids<48)].min()==2
    np.testing.assert_allclose(p[0][(mids>=16)&(mids<24)],.7)
    # The distinct 24 and 32 boundaries must not collapse by hop rounding.
    assert {8,16,24,32,40,48}.issubset(set(edges))


def test_frequency_mean_is_not_fraction_of_bins_above_threshold():
    masks=np.array([[[.9,0,0,0,0],[.3,.3,.3,.3,.3]]])
    nsd=np.array([[.8,.8],[.1,.9],[.1,.1]])
    spatial,overlap,clean=gate_overlap(masks.mean(-1),nsd)
    np.testing.assert_array_equal(spatial,[[False,True]])
    np.testing.assert_array_equal(overlap,[False,True])
    assert not clean.any()
    np.testing.assert_array_equal(clean,gate_overlap(masks.mean(-1),nsd[::-1])[2])


def test_uncovered_time_and_non_sample_timestamps_rejected():
    w=[dict(posterior=np.ones((1,2)),cell_edges=np.array([10,20,30]),start=10,end=30)]
    with pytest.raises(ValueError,match='Uncovered'):
        combine_windows(w,30,np.array([0,30]))
    with pytest.raises(ValueError,match='sample grid'):
        sample_times([0,.00001],16000)
    np.testing.assert_array_equal(sample_times([0,45,90],16000),[0,720000,1440000])
