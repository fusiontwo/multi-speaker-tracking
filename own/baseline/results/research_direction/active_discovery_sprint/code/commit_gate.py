"""Evaluate a public commit gate above a shared provisional inventory, with a real measured service allowance."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from common import OUT, SCRATCH, cohort, digest, read, save
from active import BASES, PERIOD, VARIANTS, profiles
from inventory import load_features
from scoring import refs, score_session, rates


def publish(events,veto,n,buffered=True,service=None):
    public=set();debt={};result=[]
    for i,e in enumerate(events):
        e=e.copy();b=int(e['block']);k=int(e['track'])
        end=min(n,(b//PERIOD+1)*PERIOD) if buffered else b+1
        e['emit_s']=float(end)+(service or {}).get(b//PERIOD,0.)
        if e['action']=='DEFER':
            result.append(e);continue
        if i in veto:
            if k not in public:debt[k]=(b,set())
            e.update(action='DEFER',track=-1,reason='verification_veto')
        elif k in public:
            e['action']='REUSE'
        else:
            if k in debt:
                first,support=debt[k]
                support.add(b)
                if len(support)<2 or b-first<2:
                    e.update(action='DEFER',track=-1,reason='waiting_after_veto')
                    result.append(e);continue
            e['action']='NEW';public.add(k)
        result.append(e)
    return result


def calibrate():
    # Choose the veto operating point on calibration-room endpoints only, not on test requests.
    tab=pd.read_csv(OUT/'dev_verification_requests.csv.gz')
    records=[];truth={}
    for r in cohort('dev'):
        if r['session'] not in set(tab.session):continue
        sid=r['session'];events=pd.read_csv(OUT/'blind/dev'/(sid+'.csv.gz'))
        for base in BASES:
            ev=events[events.policy==base].to_dict('records')
            scored=score_session(ev,refs(sid),details=True)['logs']
            for ix,v in enumerate(scored):
                # Primary objective is correct public ID, preserving correct USE is twice as valuable as blocking a wrong label.
                known=v['witness']!=-2
                truth[(sid,base,ix)]=(known,bool(v['correct']),v['birth_label'])
    rules={}
    for base in BASES:
        for m in ['spatial','extra_acoustic','joint']:
            g=tab[(tab.base==base)&(tab.selection=='uncertain')].copy()
            lab=[truth[(z.session,base,z.ix)] for z in g.itertuples()]
            known=np.array([v[0] for v in lab]);good=np.array([v[1] for v in lab])
            curve=[]
            for t in [-1.,*np.quantile(g[m],[.05,.1,.2,.3,.4,.5,.6])]:
                reject=g[m].to_numpy()<t
                harm=int((reject&known&good).sum());saved=int((reject&known&~good).sum())
                row=dict(base=base,feature=m,threshold=float(t),confirmed_wrong_blocked=saved,
                         confirmed_correct_blocked=harm,unresolved_blocked=int((reject&~known).sum()),
                         utility=saved-2*harm,eligible=len(g),known=int(known.sum()))
                records.append(row);curve.append(row)
            rules[base+'_'+m]=max(curve,key=lambda z:(z['utility'],-z['confirmed_correct_blocked'],-z['threshold']))['threshold']
    pd.DataFrame(records).to_csv(OUT/'dev_gate_grid.csv',index=False)
    # All choices get the same per-window deadline and allowance. Outputs completing outside it are ignored.
    # These are batched-policy replays against measured kernel times, not a real-time OS guarantee.
    deadline=float(np.ceil(1000*np.quantile(tab.joint_s,.99)*1.25)/1000)
    save(OUT/'frozen_gate.json',dict(thresholds=rules,deadline_seconds=deadline,
             trigger_evidence='Development contains both correct and incorrect commits on the eager proposal stream.',
             calibrated_sessions=sorted(tab.session.unique()),objective='confirmed wrong vetoed minus twice confirmed correct vetoed, unresolved excluded',
             actual_measurements=digest(OUT/'dev_verification_requests.csv.gz')))


def score_gate_one(args):
    row,request,gate=args
    sid=row['session'];stage=row['split'];ref=refs(sid);n=len(ref['owner'])
    raw=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
    mono=score_session(raw[raw.policy=='mono_immediate'].to_dict('records'),ref)
    all_rows=[];costs=[];upper=[];decisions=[]
    for base in BASES:
        ev=raw[raw.policy==base].to_dict('records')
        original=score_session(ev,ref,mono,details=True)
        # Build the same eligibility pools as the blind requester. Only this oracle chooses using current correctness.
        _,pools=profiles(ev,load_features(sid))
        for stride in [1,2,4]:
            eligible=[k for k in pools if k%stride==0]
            oracle={}
            for ep in eligible:
                wrong=[i for i in pools[ep] if original['logs'][i]['birth_label'] in ('duplicate','silence')]
                if wrong:oracle[wrong[0]]=ep
            upper.append(dict(session=sid,base=base,stride=stride,slots=len(eligible),
                     baseline_confirmed_false=int(original['metrics']['birth_duplicate']+original['metrics']['birth_silence']),
                     oracle_first_false_vetoes=len(oracle)))
            for variant in [*VARIANTS,'oracle_first_false','unbuffered_none']:
                veto=set();measured=0.;charged=0.;completed=0;requested=0;expired=0;service={}
                if variant=='oracle_first_false':
                    veto=set(oracle);requested=len(eligible)
                elif variant not in ['none','unbuffered_none']:
                    subset=request[(request.base==base)&(request.variant==variant)&(request.stride==stride)]
                    assert len(subset)==len(eligible)
                    for q in subset.itertuples():
                        measured+=q.seconds
                        charged+=min(q.seconds,gate['deadline_seconds'])
                        service[q.epoch]=min(q.seconds,gate['deadline_seconds'])
                        requested+=1
                        if q.late:expired+=1
                        else:completed+=1
                        if q.veto:veto.add(int(q.ix))
                system=publish(ev,veto,n,buffered=variant!='unbuffered_none',service=service)
                s=score_session(system,ref,mono)
                label=dict(session=sid,room=row['room'],cohort=row['cohort'],base=base,stride=stride,variant=variant)
                all_rows.append(dict(**label,**s['metrics']))
                costs.append(dict(**label,requested=requested,completed=completed,expired=expired,vetoes=len(veto),
                             measured_s=measured,deadline_charged_s=charged,common_budget_s=len(eligible)*gate['deadline_seconds']))
                if stride==1 and variant in ['none','fixed_spatial','uncertain_spatial','uncertain_joint','oracle_first_false']:
                    for i in sorted(veto):
                        o=original['logs'][i]
                        decisions.append(dict(**label,ix=i,block=ev[i]['block'],before=ev[i]['action'],witness=o['witness'],
                                              correct_before=o['correct'],birth_before=o['birth_label']))
    return all_rows,costs,upper,decisions


def evaluate(stage,workers):
    gate=read(OUT/'frozen_gate.json')
    path=OUT/(stage+'_blind_gate.csv.gz')
    assert digest(path)==read(OUT/(stage+'_gate_receipt.json'))['decisions']
    req=pd.read_csv(path)
    items=[(r,req[req.session==r['session']],gate) for r in cohort(stage) if r['session'] in set(req.session)]
    with ProcessPoolExecutor(workers) as pool:result=list(pool.map(score_gate_one,items))
    for j,name in enumerate(['gate_metrics','gate_cost','gate_oracle_bound','gate_vetoes']):
        pd.DataFrame([r for x in result for r in x[j]]).fillna(0).to_csv(OUT/(stage+'_'+name+'.csv.gz'),index=False,
                                                         compression={'method':'gzip','mtime':0})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['calibrate','dev','test']);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.stage=='calibrate':calibrate()
    else:evaluate(a.stage,a.workers)
