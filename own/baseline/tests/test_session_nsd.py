import ast
from pathlib import Path
import numpy as np
import pytest
from baselines.mca_dcf_ds.session_nsd import window_starts, select_speakers, identity_overlap_mean, binary_segments


def test_window_enumeration_against_executed_author_source():
    source=Path('vendor/nsd_ms2s/local/decode_MULTI_SE_MA_MSE_S2S_CH_fusion.py').read_text()
    tree=ast.parse(source)
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_single_channel_feature')
    for total in [800,801,900,1600,60377]:
        env={'load_htk':lambda p:(total,np.zeros((total,40)))}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'author_window_function','exec'),env)
        _,intervals,_=env['load_single_channel_feature']('',window_len=800,hop_len=100)
        assert window_starts(total)==[start for start,_ in intervals]
    # Preserve the source's duplicated tail; do not silently deduplicate it.
    assert window_starts(800)==[0,0]


def test_real_identity_stitch_not_local_slot_average():
    p=np.array([[[.2,.4,.6],[.8,.7,.6]],[[.9,.8,.7],[.1,.2,.3]]])
    mean,counts,windows=identity_overlap_mean(p,[0,2],[[0,-1],[1,0]],5,3)
    np.testing.assert_allclose(mean,[[.2,.4,.35,.2,.3],[0,0,.9,.8,.7],[0,0,0,0,0]])
    np.testing.assert_array_equal(counts,[[1,1,2,1,1],[0,0,1,1,1],[0,0,0,0,0]])
    np.testing.assert_array_equal(windows,[1,1,2,1,1])
    with pytest.raises(ValueError,match='Uncovered'):
        identity_overlap_mean(p,[0,4],[[0,-1],[1,0]],7,3)
    with pytest.raises(ValueError,match='Repeated'):
        identity_overlap_mean(p,[0,2],[[0,0],[1,0]],5,3)


def test_selection_and_half_open_intervals():
    prior=np.arange(6,dtype=float)[:,None]*np.ones((1,5))/5
    np.testing.assert_array_equal(select_speakers(prior),[2,3,4,5])
    np.testing.assert_array_equal(select_speakers(prior[:4]),[1,2,3])
    assert len(select_speakers(np.zeros((8,800))))==0
    result=binary_segments(np.array([[False,True,True,False,True]]),['s'],np.arange(6)*.01)
    assert result==[dict(speaker='s',start=.01,end=.03),dict(speaker='s',start=.04,end=.05)]
