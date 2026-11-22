import pandas as pd
import pytest

from experiments.notsofar_native_actions import analyze, fixed_words


def test_unmapped_hypothesis_stays_an_insertion():
    source=dict(session_id='m',start_time=1.,end_time=2.,words='go')
    reference=[dict(source,speaker='Alice',utterance_id='u')]
    hyp=[dict(source,speaker='1'),dict(source,speaker='unknown')]
    counts,added=fixed_words(reference,hyp,{'1':'Alice'},5)
    assert counts['u']=={'correct':1}
    assert added==[hyp[1]]


def test_same_meeting_instances_and_frozen_fixed_action():
    profiles={'ch_0':[0.,0.,1.],'spatial':[1.,0.,0.],'adapted':[0.,1.,1.]}
    rows=[dict(session='m',recording=d,utterance_id=str(i),action=a,coverage=v,
               ref_words=2,correct_words=2 if i==2 else 0)
          for d in ['array1','array2'] for a,values in profiles.items() for i,v in enumerate(values)]
    df=pd.DataFrame(rows)
    cfg=dict(initial_action='ch_0',miss_below=.05,covered_at_least=.5)
    s,mat=analyze(df,list(profiles),cfg,'spatial')
    assert (s['turn_instances'],s['unique_reference_turns'],s['meetings'])==(6,3,1)
    assert (s['best_fixed_hindsight'],s['dev_fixed'],s['any_action'])==('adapted','spatial',4)
    assert s['gap_fraction_CI95'] is None and s['oracle_gap_vs_dev_recoveries']==2
    assert s['families']['spatial']=={'recovered':2,'unique':2} and len(mat)==4
    with pytest.raises(ValueError,match='Incomplete paired'):
        analyze(df.iloc[:-1],list(profiles),cfg)
