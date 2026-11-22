import numpy as np
import pytest
from experiments.nsd_initialized_spatial import original_windows
from baselines.mca_dcf_ds.adaptation_prior import combine_windows,gate_overlap


def test_original_final_overlap_is_preserved_on_exact_window_multiple():
    assert original_windows(180)==[(0,90),(45,135),(90,180),(135,180)]
    assert original_windows(181)==[(0,90),(45,135),(90,180),(135,181)]
    with pytest.raises(ValueError,match='short-input'): original_windows(60)


def test_threshold_after_overlap_mean_and_independent_nsd_speaker_ids():
    windows=[dict(posterior=np.array([[.1,.5]]),cell_edges=np.array([0,256,512]),start=0,end=512),
             dict(posterior=np.array([[.9,.0]]),cell_edges=np.array([128,384,640]),start=128,end=640)]
    edges,p,counts=combine_windows(windows,640,np.arange(0,641,160))
    for i,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
        midpoint=(left+right)/2
        values=[]
        if midpoint<512:values.append(.1 if midpoint<256 else .5)
        if midpoint>=128:values.append(.9 if midpoint<384 else 0.)
        assert p[0,i]==pytest.approx(np.mean(values)) and counts[i]==len(values)
    nsd=np.zeros((3,len(edges)-1));nsd[:2,2]=.6
    activity,overlap,clean=gate_overlap(p,nsd)
    assert overlap[2] and not clean[:,2].any()
    assert np.array_equal(activity,p>.2)
