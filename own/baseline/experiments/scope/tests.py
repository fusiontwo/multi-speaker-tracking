import numpy as np
from .scoring import assignment
from .events import edit
from .decisions import decide
from .frontend import align
from .policy import cap

def test_overlap_identity_remains_consistent_under_local_label_permutation():
    past=[dict(start=0,end=2,speaker='S0'),dict(start=2,end=3,speaker='S1')]
    obs=[dict(start=0,end=1.8,speaker='B'),dict(start=2,end=3.8,speaker='A'),dict(start=4,end=5,speaker='C')]
    assert [h['speaker'] for h in align(obs,past,{'S0','S1'},'S')]==['S0','S1','S2']

def test_edits_leave_history_and_words_intact():
    h=[dict(start=0,end=1,speaker='A'),dict(start=1.1,end=2.1,speaker='B')]
    e=dict(anchor=1,turns=h)
    assert edit(e,dict(kind='MERGE',prev=0,to='A'))==[dict(start=0,end=2.1,speaker='A')]
    assert edit(e,dict(kind='SPLIT',cut=1.6,to='A'))[-1]==dict(start=1.6,end=2.1,speaker='A')
    assert edit(e,dict(kind='SUSPECT_MISSING'))==h
    assert h[0]['end']==1

def test_cap_counts_false_positives_and_keep_needs_no_hidden_outcomes():
    assert cap([.1,.2,.9],[0,0,1],.1)==.9
    assert decide({},'unchanged',{'models':{},'always':'channel'})==('raw',None,'KEEP')
