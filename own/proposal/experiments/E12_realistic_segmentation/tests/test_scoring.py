from common.evaluation.diarization import score
def test_overlap_single_stream_and_false_alarm():
    val,_=score([(0,2,'A'),(1,2,'B')],[(0,3,'X')],0,3)
    assert [val[k] for k in ['reference','miss','false_alarm','confusion','overlap_detected']]==[3,1,1,0,0]
def test_fixed_stream_switch():
    val,_=score([(0,1,'A'),(1,2,'B')],[(0,2,'X')],0,2)
    assert val['confusion']==1 and val['miss']==0
