import sys

import pytest

pytest.importorskip('meeteval')
pytest.importorskip('more_itertools')
pytest.importorskip('regex')
from experiments.notsofar_word_attribution import assign_words, score


def word(text,start,end,speaker,utterance=None):
    v=dict(session_id='meeting',words=text,start_time=start,end_time=end,speaker=speaker)
    if utterance is not None:v['utterance_id']=utterance
    return v


def test_assignments_preserve_uncovered_words_and_merge_duplicate_turns():
    predicted=[word('one',1.,1.5,'mix'),word('later',8.,8.5,'mix')]
    activity=[dict(speaker='B',start=1.,end=1.2),dict(speaker='B',start=1.,end=1.2),dict(speaker='A',start=1.2,end=1.5)]
    result=assign_words(predicted,activity)
    assert [r['speaker'] for r in result]==['A','unassigned']
    assert [r['words'] for r in result]==['one','later']


def test_timed_alignment_keeps_insertions_separate_from_reference_turns():
    ref=[word('hello',1.,1.1,'target','u')]
    hyp=[word('hello',20.,20.2,'stream')]
    results,counts,insertions=score(ref,hyp)
    assert results['cpWER']['errors']==0 and results['tcpWER']['errors']==2
    assert counts['u']['deletions']==1 and insertions==[('hello',20.,20.2,'stream')]
