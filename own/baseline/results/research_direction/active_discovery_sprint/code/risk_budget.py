"""Secondary operating-point audit: choose all common risk targets on dev and keep calibration/test outcomes out of selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from common import OUT,cohort,read,save,digest
from inventory import load_features,observations,run
from scoring import refs,rates,score_session
ROOT=OUT/'risk_budget'
POLICIES=['immediate','acc_acoustic','acc_spatial','acc_combined','defer_combined']

def freeze():
    grid=pd.read_csv(OUT/'dev_policy_grid.csv');rows=[]
    for risk,caps in [('false_new_per_hour',[1,3,6]),('false_or_unconfirmed_per_hour',[20,40,60])]:
        for cap in caps:
            for p in POLICIES:
                v=grid[(grid.policy==p)&(grid[risk]<=cap)]
                t=None if v.empty else v.sort_values(['recall30','first_id_accuracy','threshold'],ascending=[False,False,True]).iloc[0]
                rows.append(dict(risk=risk,cap=cap,policy=p,threshold=None if t is None else float(t.threshold),
                       dev_risk=None if t is None else float(t[risk]),dev_recall30=None if t is None else float(t.recall30)))
    save(ROOT/'rules.json',dict(rows=rows,fit_grid=digest(OUT/'dev_policy_grid.csv'),implementation=digest(Path(__file__)),
         status='Secondary after primary NOTSOFAR comparison; no test scores select targets, thresholds or policies. Uses already collected grid; no interpolation or test rate matching.'))
    return rows

def blind_one(row):
    f=load_features(row['session']);obs=observations(f,read(OUT/'frozen_rules.json')['detector'])
    rules=read(ROOT/'rules.json')
    assert rules['implementation']==digest(Path(__file__))
    choices=sorted(set((r['policy'],r['threshold']) for r in rules['rows'] if r['threshold'] is not None))
    out=[]
    for p,t in choices:
        v=pd.DataFrame(run(obs,p,t))[['block','branch','action','track','emit_s']]
        out.append(v.assign(policy=p,threshold=t))
    sid=row['session'];dest=ROOT/'blind'/(sid+'.csv.gz');dest.parent.mkdir(exist_ok=True)
    pd.concat(out).to_csv(dest,index=False,compression={'method':'gzip','mtime':0});return sid,digest(dest)

def poolrows():
    allow=set(read(OUT/'frozen_rules.json')['calibration_sessions'])
    return [r for r in cohort() if r['split']=='test' or r['session'] in allow]

def score_one(r):
    sid=r['session'];p=ROOT/'blind'/(sid+'.csv.gz')
    assert digest(p)==read(ROOT/'seal.json')[sid]
    d=pd.read_csv(p);ref=refs(sid);raw=pd.read_csv(OUT/'blind'/r['split']/(sid+'.csv.gz'))
    base=score_session(raw[raw.policy=='mono_immediate'].to_dict('records'),ref)
    out=[]
    for (name,t),g in d.groupby(['policy','threshold']):
        result=score_session(g.to_dict('records'),ref,base)
        out.append(dict(session=sid,cohort=r['cohort'],policy=name,threshold=t,**result['metrics']))
    return out

def score(workers):
    with ProcessPoolExecutor(workers) as ex:data=list(ex.map(score_one,poolrows()))
    m=pd.DataFrame([x for rr in data for x in rr]).fillna(0)
    m.to_csv(ROOT/'by_meeting.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    out=[]
    for rule in read(ROOT/'rules.json')['rows']:
        if rule['threshold'] is None:continue
        d=m[(m.policy==rule['policy'])&np.isclose(m.threshold,rule['threshold'])]
        for group,v in d.groupby('cohort'):
            z=v.sum(numeric_only=True)
            out.append(dict(cohort=group,meetings=len(v),**rule,**rates(z),birth_correct=z.get('birth_correct',0),new=z.new,
                      duplicate=z.get('birth_duplicate',0),silence=z.get('birth_silence',0),unresolved=z.get('birth_unresolved',0)))
    pd.DataFrame(out).to_csv(ROOT/'summary.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','blind','score']);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.stage=='freeze':freeze()
    elif a.stage=='blind':
        with ProcessPoolExecutor(a.workers) as ex:save(ROOT/'seal.json',dict(ex.map(blind_one,poolrows())))
    else:score(a.workers)
