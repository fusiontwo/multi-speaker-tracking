"""Paired hardware replay. Both selectors pay for precisely the same union of waveform jobs.

One label-blind selection is revealed to each policy. This exact-cost instrument
isolates the value of choosing a time to inspect. Single-selector deployment
costs are measured separately. On a joint deadline miss both abstain from veto.
"""
import argparse
import numpy as np
import pandas as pd
from active import BASES
from commit_gate import publish
from common import OUT,cohort,digest,read,save
from scoring import refs,score_session


def seal(stage):
    parts=[]
    gate=read(OUT/'frozen_gate.json')
    p=OUT/(stage+'_blind_gate.csv.gz');assert digest(p)==read(OUT/(stage+'_gate_receipt.json'))['decisions']
    t=pd.read_csv(p)
    for method in ['spatial','joint']:
        ix=t.variant.isin(['fixed_'+method,'uncertain_'+method]);g=t[ix].copy()
        g['selection']=g.variant.str.split('_').str[0]
        parts.append((method,g,gate['deadline_seconds']))
    p=OUT/(stage+'_separator_sealed.csv.gz')
    assert digest(p)==read(OUT/(stage+'_separator_seal.json'))['decisions']
    g=pd.read_csv(p).assign(base=BASES[0],stride=4)
    parts.append(('separator',g,read(OUT/'separator_rule.json')['deadline_seconds']))
    result=[]
    for method,g,limit in parts:
        for (sid,base,stride,epoch),v in g.groupby(['session','base','stride','epoch']):
            assert set(v.selection)=={'fixed','uncertain'} and len(v)==2
            jobs=v.drop_duplicates('ix')
            used=jobs.seconds.sum()
            for q in v.itertuples():
                result.append(dict(session=sid,base=base,stride=stride,epoch=epoch,feature=method,selection=q.selection,ix=q.ix,
                       union_jobs=len(jobs),union_s=used,completed=used<=2*limit,service_s=min(used,2*limit),
                       veto=q.veto and used<=2*limit))
    dest=OUT/(stage+'_equal_cost_actions.csv.gz')
    pd.DataFrame(result).to_csv(dest,index=False,compression={'method':'gzip','mtime':0})
    save(OUT/(stage+'_equal_cost_seal.json'),{'decisions':digest(dest)})


def score(stage):
    dest=OUT/(stage+'_equal_cost_actions.csv.gz');assert digest(dest)==read(OUT/(stage+'_equal_cost_seal.json'))['decisions']
    req=pd.read_csv(dest);out=[]
    for row in cohort(stage):
        sid=row['session'];v=req[req.session==sid]
        if v.empty:continue
        raw=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
        ref=refs(sid);mono=score_session(raw[raw.policy=='mono_immediate'].to_dict('records'),ref)
        for (base,stride,f,selector),g in v.groupby(['base','stride','feature','selection']):
            ev=raw[raw.policy==base].to_dict('records')
            service=dict(zip(g.epoch,g.service_s));veto=set(g.loc[g.veto,'ix'])
            z=score_session(publish(ev,veto,len(ref['owner']),service=service),ref,mono)['metrics']
            out.append(dict(session=sid,cohort=row['cohort'],room=row['room'],base=base,stride=stride,feature=f,selection=selector,
                          exact_same_compute_s=g.union_s.sum(),jobs=g.union_jobs.sum(),calls=len(g),vetoes=len(veto),**z))
    pd.DataFrame(out).fillna(0).to_csv(OUT/(stage+'_equal_cost_metrics.csv.gz'),index=False,compression={'method':'gzip','mtime':0})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['seal','score']);p.add_argument('--split',required=True);a=p.parse_args()
    (seal if a.job=='seal' else score)(a.split)
