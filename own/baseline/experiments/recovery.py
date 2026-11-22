"""C/D/E analysis of measured actions only. No synthetic benchmark outcomes.

Each action includes an inference-time recovery_claimed flag, measured correctness
and harm labels, and action-specific processing/ASR/postprocessing cost. Shared
candidate/feature costs are charged once by recovery_analysis. Unobserved cells
remain missing, not failures; an attempted action is not itself a recovery claim.
"""
from collections import defaultdict
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint

REQUIRED=('dataset','session','utterance_id','action','baseline_correct','correct_after','recovery_claimed','hallucination','duplicate','wrong_speaker','damaged_words','artifact','additional_seconds','cost_includes_all_stages')

def validate(rows):
    seen=set();baselines={}
    for r in rows:
        for k in REQUIRED:
            if k not in r or r[k] is None:raise ValueError(f'Missing measured field {k}')
        if not np.isfinite(r['additional_seconds']) or r['additional_seconds']<0 or not r['cost_includes_all_stages']:raise ValueError('Incomplete/nonfinite/negative cost')
        for k in ['baseline_correct','correct_after','recovery_claimed','hallucination','duplicate','wrong_speaker','artifact','cost_includes_all_stages']:
            if not isinstance(r[k],bool):raise ValueError(f'Expected measured boolean {k}')
        if not isinstance(r['damaged_words'],int) or isinstance(r['damaged_words'],bool) or r['damaged_words']<0:raise ValueError('Expected nonnegative damaged-word count')
        unit=(r['dataset'],r['session'],r['utterance_id'])
        if unit in baselines and baselines[unit]!=r['baseline_correct']:raise ValueError('Actions disagree about original baseline correctness')
        baselines[unit]=r['baseline_correct']
        key=(r['dataset'],r['session'],r['utterance_id'],r['action'])
        if key in seen:raise ValueError('Duplicate measured action')
        seen.add(key)

def is_damage(r):
    return bool(r['hallucination'] or r['duplicate'] or r['wrong_speaker'] or r['damaged_words'] or r['artifact'] or (r['baseline_correct'] and not r['correct_after']))

def is_recovery(r):
    return bool(r['recovery_claimed'] and not r['baseline_correct'] and r['correct_after'] and not is_damage(r))

def summarize(selected,denominator_missed):
    validate(selected)
    if denominator_missed<0:raise ValueError('Negative missed-utterance denominator')
    correct=sum(is_recovery(r) for r in selected);claims=sum(r['recovery_claimed'] for r in selected)
    false=sum(is_damage(r) or (r['recovery_claimed'] and not is_recovery(r)) for r in selected);cost=sum(r['additional_seconds'] for r in selected)
    if correct>denominator_missed:raise ValueError('Recovery count exceeds missed-utterance denominator')
    return dict(correct_recoveries=correct,false_or_damaged_recoveries=false,selected=len(selected),
        recovery_recall=correct/denominator_missed if denominator_missed else None,
        recovery_precision=correct/claims if claims else None,claimed_recoveries=claims,
        success_per_attempt=correct/len(selected) if selected else None,additional_seconds=cost,
        recovery_per_additional_second=correct/cost if cost else None)

def matrix(rows):
    validate(rows);units=sorted({(r['dataset'],r['session'],r['utterance_id']) for r in rows});actions=sorted({r['action'] for r in rows})
    values=np.full((len(units),len(actions)),np.nan);lookup={}
    for r in rows:
        unit=(r['dataset'],r['session'],r['utterance_id']);i,j=units.index(unit),actions.index(r['action'])
        values[i,j]=int(is_recovery(r));lookup[(i,j)]=r
    return units,actions,values,lookup

def complementarity(rows):
    units,actions,values,_=matrix(rows)
    # Restrict comparisons to complete matched candidate sets, report coverage explicitly.
    complete=np.isfinite(values).all(1);v=values[complete];counts=v.sum(0) if len(v) else np.zeros(len(actions))
    unique=((v==1)&(v.sum(1,keepdims=True)==1)).sum(0) if len(v) else np.zeros(len(actions))
    oracle=int((v.sum(1)>0).sum()) if len(v) else 0
    return dict(actions=actions,complete_units=int(complete.sum()),total_units=len(units),success_counts=counts.tolist(),unique_recoveries=unique.tolist(),
        oracle_recovered=oracle,best_fixed_recovered=int(counts.max()) if len(counts) else 0,oracle_gap=oracle-int(counts.max()) if len(counts) else 0)

def oracle_budget(rows,budget):
    """Exact multiple-choice 0-1 knapsack via MILP. AT MOST one action per utterance.
    This upper bound sees evaluation labels; it is never an inference policy.
    """
    validate(rows)
    if not np.isfinite(budget) or budget<0:raise ValueError('Nonfinite/negative action budget')
    # A zero-benefit action can never improve this upper bound. Removing it also
    # prevents a MILP tie from selecting damage or spending useless compute.
    rows=[r for r in rows if is_recovery(r)]
    if not rows:return []
    units=sorted({(r['dataset'],r['session'],r['utterance_id']) for r in rows});A=np.zeros((len(units)+1,len(rows)))
    gains=[]
    for i,r in enumerate(rows):
        A[0,i]=r['additional_seconds'];A[1+units.index((r['dataset'],r['session'],r['utterance_id'])),i]=1
        gains.append(int(is_recovery(r)))
    result=milp(c=-np.asarray(gains,dtype=float),integrality=np.ones(len(rows)),bounds=Bounds(0,1),
        constraints=LinearConstraint(A,np.zeros(len(units)+1),np.r_[budget,np.ones(len(units))]))
    if not result.success:raise RuntimeError(result.message)
    return [r for r,x in zip(rows,result.x) if x>.5]

def heuristic_budget(rows,budget,policy,seed=2026,action=None):
    """Only supplied inference-time score fields drive heuristics. GT is never inspected."""
    validate(rows)
    if not np.isfinite(budget) or budget<0:raise ValueError('Nonfinite/negative action budget')
    rng=np.random.default_rng(seed);work=list(rows)
    if policy=='fixed':
        if action is None:raise ValueError('Fixed action must be chosen on dev')
        work=[r for r in work if r['action']==action];work.sort(key=lambda r:(r['session'],r['utterance_id']))
    elif policy=='random':rng.shuffle(work)
    elif policy in ['confidence','channel_quality']:
        key={'confidence':'candidate_uncertainty','channel_quality':'channel_quality_score'}[policy]
        if any(r.get(key) is None or not np.isfinite(r[key]) for r in work):raise ValueError('Missing/nonfinite inference-time scores')
        work.sort(key=lambda r:-r[key])
    else:raise ValueError(policy)
    chosen=[];seen=set();cost=0.
    for r in work:
        key=(r['dataset'],r['session'],r['utterance_id'])
        if key not in seen and cost+r['additional_seconds']<=budget:
            chosen.append(r);cost+=r['additional_seconds'];seen.add(key)
    return chosen
