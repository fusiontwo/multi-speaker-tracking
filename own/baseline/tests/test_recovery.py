import pytest
from experiments.recovery import oracle_budget,complementarity,heuristic_budget,summarize,validate

def rows():
 out=[]
 for u,a,ok,cost in [('u1','a',True,2),('u1','b',False,1),('u2','a',False,1),('u2','b',True,3)]:
  out.append(dict(dataset='fixture',session='s',utterance_id=u,action=a,baseline_correct=False,correct_after=ok,recovery_claimed=True,hallucination=False,duplicate=False,wrong_speaker=False,damaged_words=0,artifact=False,additional_seconds=cost,cost_includes_all_stages=True))
 return out

def test_oracle_is_optimal_and_no_double_count():
 r=rows();picked=oracle_budget(r,5)
 assert sum(x['correct_after'] for x in picked)==2
 assert len({x['utterance_id'] for x in picked})==len(picked)
 assert sum(x['additional_seconds'] for x in oracle_budget(r,2))<=2
 assert complementarity(r)['oracle_gap']==1

def test_random_not_label_dependent():
 a=rows();b=[dict(x,correct_after=not x['correct_after']) for x in a]
 keys=lambda xs:[(x['utterance_id'],x['action']) for x in xs]
 assert keys(heuristic_budget(a,4,'random'))==keys(heuristic_budget(b,4,'random'))

def test_oracle_never_selects_free_damage():
 r=rows();r.append(dict(r[0],utterance_id='damage',action='free',correct_after=True,artifact=True,additional_seconds=0))
 assert all(not x['artifact'] for x in oracle_budget(r,5))

def test_missing_and_inconsistent_measurements_rejected():
 r=rows();r[0]['additional_seconds']=float('nan')
 with pytest.raises(ValueError):validate(r)
 r=rows();r[1]['baseline_correct']=True
 with pytest.raises(ValueError):validate(r)
 with pytest.raises(ValueError):heuristic_budget(rows(),float('inf'),'random')

def test_precision_counts_claims_not_bypassed_attempts():
 r=rows();selected=[r[0],dict(r[2],recovery_claimed=False)]
 s=summarize(selected,2)
 assert s['recovery_precision']==1 and s['success_per_attempt']==.5 and s['recovery_recall']==.5
 assert summarize([r[1]],2)['false_or_damaged_recoveries']==1
