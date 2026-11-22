from evaluation.metrics import diarization
from evaluation.records import attach_prediction, overlapping_pieces


def test_windows_in_different_scoring_regions_skip_touching_edges():
    pieces=[(0,1,{'a'}),(1,2,{'a','b'}),(3,4,{'c'}),(4,6,{'d'})]
    result=list(overlapping_pieces(pieces,[0,1,3,4],[1,2,4,6],[(1,2),(3.5,4)]))
    assert result==[(1,{'a','b'}),(.5,{'c'})]


def test_overlap_and_recall_across_uem_gap():
    def interval(sp,a,b):
        return dict(utterance_id=sp,speaker=sp,start=a,end=b,duration=b-a)
    reference=[interval('a',0,5),interval('b',1,3.5)]
    hyp=[interval('x',0,2),interval('y',3,4)]
    uem=[[0,2],[3,5]]
    sess=dict(dataset='test',split='dev',session='s',leakage_group='s',uem=uem,utterances=reference)
    rows=attach_prediction(sess,'mic','method',hyp,diarization(reference,hyp,uem))
    a,b=rows
    assert a['scored_duration']==4 and a['overlap_duration']==1.5
    assert a['mapped_activity_recall']==.5 and a['overlap_miss_seconds']==.5
    assert b['scored_duration']==1.5 and b['overlap_ratio']==1
    assert b['mapped_activity_recall']==.5/1.5 and b['overlap_miss_seconds']==1
