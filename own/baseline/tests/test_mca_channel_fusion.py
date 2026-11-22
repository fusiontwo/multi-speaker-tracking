import ast
from pathlib import Path
import numpy as np
import pytest
from baselines.mca_dcf_ds.channel_fusion import fuse


def test_channel_mean_matches_actual_author_function_before_threshold(tmp_path):
    # Execute the actual unchanged author fusion function in isolation.
    path=Path('vendor/nsd_ms2s/local/decode_MULTI_SE_MA_MSE_S2S_CH_fusion.py')
    tree=ast.parse(path.read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='preds_to_rttm')
    namespace={'np':np};exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),namespace)
    probabilities=[np.array([[.4,.8,.2],[.9,.7,.1]]),np.array([[.8,.3,.2],[.4,.2,.9]])]
    rows=[dict(channel=c,speakers=['s1','s2'],boundaries_seconds=np.arange(4)*.01,
        speaker_coverage=np.ones((2,3),int),activity=x) for c,x in enumerate(probabilities)]
    expected=tmp_path/'author.npy'
    namespace['preds_to_rttm']([([x],[(0,3)]) for x in probabilities],3,str(expected),'session')
    np.testing.assert_allclose(fuse(rows),np.load(expected),atol=3e-16,rtol=0)
    assert bool((fuse(rows)>.5)[0,0])
    assert not bool(((probabilities[0]>.5)&(probabilities[1]>.5))[0,0])


def test_channel_fusion_rejects_identity_time_and_support_mismatch():
    one=dict(channel=0,speakers=['a'],boundaries_seconds=np.arange(3)*.01,
        speaker_coverage=np.ones((1,2),int),activity=np.array([[.2,.8]]))
    for changes in [dict(channel=0),dict(speakers=['b']),dict(boundaries_seconds=np.arange(3)*.02),
            dict(speaker_coverage=np.zeros((1,2),int))]:
        with pytest.raises(ValueError):fuse([one,dict(one,channel=1)|changes])
