from experiments.replay_verified_words import transcript
from experiments.replay_utterance_reference import partition


def test_segment_crossing_reference_boundary_retains_ambiguity():
    words,ambiguous=transcript([dict(start=.5,end=2.5,text='two words')],1,2)
    assert words==['two','words'] and ambiguous
    assert transcript([dict(start=.99,end=1.4,text='Yes')],1,2)==(['yes'],False)


def test_source_text_partition_requires_unique_complete_coverage():
    assert partition(['one','two'],{'x':['one'],'y':['two']})==[['x','y']]
    assert len(partition(['one'],{'x':['one'],'z':['one']}))==2
    assert partition(['one','more'],{'x':['one']})==[]
