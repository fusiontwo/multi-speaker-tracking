import pytest
from experiments.recovery_pilot_analysis import budget_oracle,phrase_matches,prefix_policy


def test_budget_prefix_is_nested_without_looking_at_outcomes():
    rows=[dict(case=0,seconds=5.,gain=0),dict(case=1,seconds=1.,gain=1)]
    choose=lambda rs:rs[0]
    assert prefix_policy(rows,4.,[0,1],choose)==[]
    assert prefix_policy(rows,5.,[0,1],choose)==rows[:1]
    assert prefix_policy(rows,6.,[0,1],choose)==rows


def test_segment_oracle_cost_and_damage():
    rows=[dict(case=0,action='a',gain=2,damage=0,seconds=5.),
          dict(case=0,action='b',gain=2,damage=0,seconds=3.),
          dict(case=1,action='a',gain=1,damage=1,seconds=1.)]
    chosen=budget_oracle(rows,4.)
    assert [(x['case'],x['action']) for x in chosen]==[(0,'b'),(1,'a')]
    safe=budget_oracle(rows,4.,True)
    assert [(x['case'],x['action']) for x in safe]==[(0,'b')]
    assert budget_oracle(rows,100.,True)==safe  # exact cost tie-break, no wasted actions


def test_phrase_rule_is_not_plain_substring_or_speaker_identity():
    output={'segments':{'stream0':[{'words':[{'word':'the','start':1.,'end':1.2},
                     {'word':'cat','start':1.3,'end':1.5}]}]}}
    assert phrase_matches(output,'THE CAT',1.,1.5,.1)['timed_phrase_correct']
    mismatch=phrase_matches(output,'THE CAT',3.,3.5,.1)
    assert mismatch['lexical_phrase_any_time'] and not mismatch['timed_phrase_correct']
    assert not phrase_matches(output,'HE CAT',1.,1.5,.1)['timed_phrase_correct']
