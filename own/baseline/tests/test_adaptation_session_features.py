import numpy as np
import pytest
from baselines.mca_dcf_ds.adaptation_session_features import select_enrollment,exact_pcm16


def test_session_enrollment_requires_same_source_and_keeps_identity_order(tmp_path):
    p=str(tmp_path/'raw.wav')
    meta=dict(session='session',conditioning='estimated',audio_path=p,speakers=['a','b'])
    x=np.arange(200,dtype=np.float32).reshape(2,100)
    np.testing.assert_array_equal(select_enrollment(meta,x,'session',p,['b','a']),x[::-1])
    for session,path,speakers in [('other',p,['a']),('session',p+'other',['a']),('session',p,['c'])]:
        with pytest.raises(ValueError):select_enrollment(meta,x,session,path,speakers)
    meta['conditioning']='oracle'
    with pytest.raises(ValueError):select_enrollment(meta,x,'session',p,['a'])


def test_pcm_conversion_never_clips_or_quantizes_in_this_profile():
    raw=np.array([-32768,-2,0,32767],np.int16)
    np.testing.assert_array_equal(exact_pcm16(raw.astype(np.float32)/32768),raw)
    for x in [np.array([1.]),np.array([.00001]),np.array([np.nan])]:
        with pytest.raises(ValueError):exact_pcm16(x)
