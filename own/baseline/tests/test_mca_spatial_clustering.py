import numpy as np
import pytest
from baselines.mca_dcf_ds.spatial_clustering import long_window_masks, activity_from_masks
from baselines.mca_dcf_ds.components import clean_spatial_prior
import torch


def fixture():
    rng=np.random.default_rng(17)
    z=rng.normal(size=(3,5,210))+1j*rng.normal(size=(3,5,210))
    a=np.zeros((2,210));a[0,:130]=1;a[1,100:]=1
    return z,a


def run(z,a):
    return long_window_masks(z,a,iterations=5,eigenvalue_floor=1e-6,
        covariance_norm='eigenvalue',weight_constant_axis=(-3,),window_seconds=1.6,hop_seconds=.8)


def test_cacgmm_probabilities_and_channel_permutation():
    z,a=fixture();m,p=run(z,a)
    assert m.shape==(3,5,210) and np.isfinite(m).all()
    np.testing.assert_allclose(m.sum(axis=0),1,atol=1e-10)
    assert p['windows'][-1]['end_frame']==210
    shuffled,_=run(z[[2,0,1]],a)
    np.testing.assert_allclose(m,shuffled,atol=1e-8)


def test_cacgmm_angular_scale_invariance_and_mono_rejection():
    z,a=fixture();m,_=run(z,a)
    scale=np.linspace(.1,2,z.shape[-1])
    scaled,_=run(z*scale,a)
    np.testing.assert_allclose(m,scaled,atol=1e-8)
    with pytest.raises(ValueError):run(z[:1],a)


def test_spatial_activity_axis_and_nsd_overlap_filter():
    m=np.zeros((3,4,8));m[0,:,:4]=.6;m[1,:,3:]=.6
    activity=activity_from_masks(m)
    nsd=torch.from_numpy(activity.astype(float))
    cleaned=clean_spatial_prior(torch.from_numpy(m[:-1].transpose(0,2,1)),nsd)
    assert not cleaned[:,3].any()
    assert cleaned[0,0] and cleaned[1,7]
