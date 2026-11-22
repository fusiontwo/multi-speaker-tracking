import random
import numpy as np
import pytest
from baselines.mca_dcf_ds.adaptation_data import candidates, sample_pool, render, label_statistics, schedule, load_scheduler


def test_exclusive_candidate_runs_keep_sample_edges_and_gaps():
    edges=np.array([0,3,8,10,15,16])
    labels=np.array([[1,1,1,0,1],[0,1,0,0,0]],dtype=bool)
    rows=candidates(edges,labels,['a','b'])
    assert [(r['speaker_id'],r['start_sample'],r['end_sample']) for r in rows]==[('a',0,3),('a',8,10),('a',15,16)]
    selected,missing=sample_pool(rows,['a','b'],10,random.Random(1))
    assert len(selected)==3 and missing==[dict(speaker_id='a',available=3,requested=10),dict(speaker_id='b',available=0,requested=10)]
    with pytest.raises(ValueError):candidates(edges.astype(float),labels,['a','b'])


def test_shared_channel_offsets_no_clipping_and_partial_reads():
    x=np.zeros((10,7),np.float32)
    for c in range(7):x[c,c]=2+c
    bank={0:x,1:x[::-1].copy()}
    recipe=dict(length_samples=15,events=[dict(segment_id=0,speaker_id='a',offset_sample=0),dict(segment_id=1,speaker_id='b',offset_sample=5)])
    expected=np.zeros((15,7),np.float32);expected[:10]+=bank[0];expected[5:]+=bank[1]
    np.testing.assert_array_equal(render(recipe,bank),expected)
    np.testing.assert_array_equal(render(recipe,bank,3,12),expected[3:12])
    assert expected.max()>1 and label_statistics(recipe,bank)=={'0':0,'1':10,'2':5}


def test_original_scheduler_is_deterministic_without_changing_rng():
    pool=[dict(segment_id=i,speaker_id=str(i%2),start_sample=0,end_sample=16000) for i in range(6)]
    fn=load_scheduler();random.seed(71);np.random.seed(91)
    py=random.getstate();nr=np.random.get_state()
    a=schedule(pool,16000,2026,.3,.2,[.3,2.],fn)
    b=schedule(pool,16000,2026,.3,.2,[.3,2.],fn)
    assert a==b and random.getstate()==py
    np.testing.assert_array_equal(np.random.get_state()[1],nr[1])
    assert max(map(int,label_statistics(a,{i:np.zeros((16000,7),np.float32) for i in range(6)})))<=2


def test_gt_quality_partitions_overlap_identity_silence_and_uem_gaps():
    from experiments.mca_synthesis_analysis import quality
    pieces=[(1,2,{'A'}),(2,3,{'A','B'}),(3,4,{'B'}),(4,5,set()),(6,7,{'A'})]
    ends=[p[1] for p in pieces]
    row=dict(start_sample=0,end_sample=8*16000,speaker_id='estimated')
    assert quality(row,pieces,ends,{'estimated':'A'})==dict(correct_solo=2.,target_present_overlap=1.,wrong_identity=1.,silence=1.,outside_uem=3.)
    row.update(start_sample=2*16000,end_sample=3*16000)
    assert quality(row,pieces,ends,{'estimated':'A'})['target_present_overlap']==1.
