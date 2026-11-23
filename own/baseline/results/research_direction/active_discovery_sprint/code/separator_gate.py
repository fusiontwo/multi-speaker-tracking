"""Calibrate on dev, seal audio-only GPU vetoes, and score the fixed and uncertain sparse service."""
import argparse
import numpy as np
import pandas as pd
from active import PERIOD
from commit_gate import publish
from common import OUT, cohort, digest, read, save
from scoring import refs, score_session
from separator_check import BASELINE


def requests(stage):
    path=OUT/(stage+'_separator_requests.csv.gz')
    assert read(OUT/(stage+'_separator_receipt.json'))['requests']==digest(path)
    return pd.read_csv(path)


def calibrate():
    d=requests('dev')
    d=d[d.selection=='uncertain'].copy()
    label={}
    for sid in d.session.unique():
        raw=pd.read_csv(OUT/'blind/dev'/(sid+'.csv.gz'))
        ev=raw[raw.policy==BASELINE].to_dict('records')
        for i,q in enumerate(score_session(ev,refs(sid),details=True)['logs']):
            label[sid,i]=(q['witness']!=-2,q['correct'])
    known,good=np.array([label[r.session,r.ix] for r in d.itertuples()]).T
    curve=[]
    for t in [-1.,*np.quantile(d.confidence,[.05,.1,.2,.3,.4,.5,.6])]:
        veto=d.confidence<t
        saved=int(sum(veto&known&~good));lost=int(sum(veto&known&good))
        curve.append(dict(threshold=float(t),wrong_vetoed=saved,good_vetoed=lost,utility=saved-2*lost))
    th=max(curve,key=lambda z:(z['utility'],-z['good_vetoed'],-z['threshold']))['threshold']
    margin=float(np.ceil(1000*1.25*np.quantile(requests('dev').seconds,.99))/1000)
    save(OUT/'separator_rule.json',dict(threshold=th,grid=curve,deadline_seconds=margin,requests=digest(OUT/'dev_separator_requests.csv.gz')))


def seal(stage):
    r=requests(stage);cfg=read(OUT/'separator_rule.json')
    r['late']=r.seconds>cfg['deadline_seconds']
    r['veto']=(~r.late)&(r.confidence<cfg['threshold'])
    path=OUT/(stage+'_separator_sealed.csv.gz')
    r.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    save(OUT/(stage+'_separator_seal.json'),dict(decisions=digest(path),rule=digest(OUT/'separator_rule.json')))


def score(stage):
    p=OUT/(stage+'_separator_sealed.csv.gz')
    assert digest(p)==read(OUT/(stage+'_separator_seal.json'))['decisions']
    t=pd.read_csv(p);res=[]
    for row in cohort(stage):
        sid=row['session'];m=t[t.session==sid]
        if m.empty:continue
        raw=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
        ref=refs(sid);ev=raw[raw.policy==BASELINE].to_dict('records')
        mono=score_session(raw[raw.policy=='mono_immediate'].to_dict('records'),ref)
        for sel,g in m.groupby('selection'):
            veto=set(g.loc[g.veto,'ix'])
            deadline=read(OUT/'separator_rule.json')['deadline_seconds']
            service={q.epoch:min(q.seconds,deadline) for q in g.itertuples()}
            sys=publish(ev,veto,len(ref['owner']),service=service)
            z=score_session(sys,ref,mono)['metrics']
            res.append(dict(session=sid,room=row['room'],cohort=row['cohort'],selection=sel,requested=len(g),
                      expired=int(g.late.sum()),measured_s=g.seconds.sum(),vetoes=len(veto),**z))
    pd.DataFrame(res).fillna(0).to_csv(OUT/(stage+'_separator_metrics.csv'),index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['calibrate','seal','score']);p.add_argument('--split',default='dev')
    a=p.parse_args()
    if a.job=='calibrate':calibrate()
    elif a.job=='seal':seal(a.split)
    else:score(a.split)
