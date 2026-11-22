import numpy as np
import pytest
from baselines.mca_dcf_ds.author_mvdr import beamform,original_functions


def fixture():
    rng=np.random.default_rng(17)
    x=rng.normal(size=(7,5,40))+1j*rng.normal(size=(7,5,40))
    masks=rng.uniform(.01,.99,size=(3,5,40))
    return x,masks


def test_original_covariance_against_independent_outer_products():
    x,m=fixture();functions=original_functions()
    wta=functions['make_wta'](m[:2],m[2:])
    expected=np.where(m==m.max(0,keepdims=True),m,1e-10)
    np.testing.assert_array_equal(wta,expected)
    actual=functions['get_mask_scm'](x,wta[0])
    independent=np.stack([sum(wta[0,f,t]*np.outer(x[:,f,t],x[:,f,t].conj())
        for t in range(x.shape[-1]))+np.eye(7)*1e-15 for f in range(x.shape[1])])
    np.testing.assert_allclose(actual,independent,rtol=1e-13,atol=1e-13)


def test_author_beamformer_against_explicit_linear_solve():
    x,m=fixture();out,meta=beamform(x,m[:2],m[2:]);functions=original_functions()
    masks=functions['make_wta'](m[:2],m[2:])
    cov=[functions['get_mask_scm'](x,v) for v in masks]
    for speaker in range(2):
        solved=np.linalg.solve(cov[1-speaker]+cov[2],cov[speaker])
        denominator=np.trace(solved,axis1=-2,axis2=-1);denominator[0]+=1e-15
        weight=solved[:,:,0]/denominator[:,None]
        expected=np.einsum('fc,cft->ft',weight.conj(),x)
        np.testing.assert_allclose(out[speaker],expected,rtol=1e-12,atol=1e-12)
    assert not meta['numerical_functions_modified']


def test_wrong_channels_and_silent_time_truncation_rejected():
    x,m=fixture()
    with pytest.raises(ValueError):beamform(x[:4],m[:2],m[2:])
    with pytest.raises(ValueError):beamform(x,m[:2,:,:-1],m[2:])
