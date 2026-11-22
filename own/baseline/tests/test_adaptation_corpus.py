import importlib.util
from pathlib import Path
import numpy as np
import pytest
from baselines.mca_dcf_ds.adaptation_corpus import training_starts, validate_features, recipe_prior


def test_training_window_enumeration_matches_original_source():
    # Import just the actual method without the old reader's training imports.
    import ast
    source=Path('vendor/nsd_ms2s/local/reader_sc_s2s.py').read_text()
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and
             any(isinstance(m,ast.FunctionDef) and m.name=='prepare_segment' for m in n.body))
    method=next(m for m in cls.body if isinstance(m,ast.FunctionDef) and m.name=='prepare_segment')
    code=ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[]))
    env={};exec(compile(code,'original_reader_method','exec'),env)
    obj=type('Config',(),{'max_utt_durance':800,'frame_shift':400})()
    for frames in [800,801,1200,1600,1601,4202,7999]:
        expected=env['prepare_segment'](obj,'session',0,frames)
        assert training_starts(frames)==[r[1] for r in expected]
    with pytest.raises(ValueError):training_starts(799)


def test_features_reject_missing_enrollment_and_invalid_labels():
    x=dict(fbank=np.ones((1600,40),np.float32),ivectors=np.ones((2,100),np.float32),
           initial_activity=np.ones((2,1600),np.float32))
    m=dict(speakers=['a','b'],fbank_provenance={'frame_shift_ms':10})
    assert validate_features(x,m)==[0,400,800]
    x['ivectors']=x['ivectors'][:1]
    with pytest.raises(ValueError):validate_features(x,m)
    x['ivectors']=np.ones((2,100));x['initial_activity'][1]=0
    with pytest.raises(ValueError):validate_features(x,m)


def test_generated_prior_preserves_integer_offsets_and_rejects_wrong_identity(tmp_path):
    (tmp_path/'recipes.jsonl').write_text('{}\n')
    pool={3:dict(start_sample=100,end_sample=421,speaker_id='s')}
    recipe=dict(length_samples=1100,events=[dict(segment_id=3,speaker_id='s',offset_sample=123)])
    p=recipe_prior(recipe,pool,dict(dataset='x',session='y',recording='array'),tmp_path)
    assert p['segments']==[dict(speaker='s',start=123/16000,end=444/16000)]
    recipe['events'][0]['speaker_id']='wrong'
    with pytest.raises(ValueError):recipe_prior(recipe,pool,{},tmp_path)
