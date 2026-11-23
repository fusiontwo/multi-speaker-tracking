"""Validate an alternative close-talk attribution rule against known additive source contributions."""
import argparse
import numpy as np
import pandas as pd
from common import OUT, SCRATCH, cohort, read, save
from ownership import scores
from scoring import refs,score_session,rates


def choose():
    data=pd.read_csv(OUT/'dev_controlled_witness.csv.gz')
    ids=read(OUT/'frozen_rules.json')['fit_sessions']
    rows=[]
    for (m,split),g in data.assign(part=np.where(data.session.isin(ids),'fit','calibration')).groupby(['method','part']):
        for t in [0,.1,.2,.35,.5,.65,.75,.85,.9]:
            sel=g[g.margin>=t]
            if sel.empty:continue
            rows.append(dict(method=m,part=split,margin=t,accepted=len(sel),rooms=sel.room.nunique(),
                             sessions=sel.session.nunique(),majority=(sel.predicted==sel.dominant).mean(),
                             dominant65=((sel.predicted==sel.dominant)&(sel.fraction>=.65)).mean(),
                             conditional_correct=(sel[sel.fraction>=.65].predicted==sel[sel.fraction>=.65].dominant).mean()))
    grid=pd.DataFrame(rows);grid.to_csv(OUT/'dev_witness_grid.csv',index=False)
    fit=grid[(grid.part=='fit')&(grid.majority>=.90)&(grid.sessions>=8)&(grid.accepted>=75)]
    rule=None if fit.empty else fit.sort_values(['accepted','dominant65'],ascending=False).iloc[0]
    save(OUT/'witness_rule.json',dict(method=None if rule is None else rule.method,margin=None if rule is None else float(rule.margin),
         scope='Alternative scoring sensitivity against the louder additive input image. No CT proxy defines absolute physical truth.'))


def evaluate(stage):
    df=pd.read_csv(OUT/(stage+'_controlled_witness.csv.gz'))
    rule=read(OUT/'witness_rule.json')
    if rule['method'] is None:return
    z=df[(df.method==rule['method'])&(df.margin>=rule['margin'])].copy()
    summary=[]
    for (group,b),v in z.groupby(['cohort','branch']):
        summary.append(dict(cohort=group,branch=int(b),n=len(v),majority=(v.predicted==v.dominant).mean(),
                             high_purity_correct=((v.predicted==v.dominant)&(v.fraction>=.65)).mean()))
    save(OUT/(stage+'_controlled_validation.json'),summary)
    scores_by=[]
    for r in cohort(stage):
        sid=r['session'];base=refs(sid)
        d=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
        attr=np.load(SCRATCH/(sid+'.ownership.npy'))
        sc=scores(attr,rule['method']);hi=sc.max(-1);lo=np.sort(sc,axis=-1)[:,:,-2]
        pred=sc.argmax(-1);gap=(hi-lo)/np.maximum(hi,1.e-6)
        valid=np.isfinite(hi)&(gap>=rule['margin'])
        lookup=np.take_along_axis(base['coverage'][:,None,:],pred[:,:,None],axis=-1)[:,:,0]
        for variant in ['singleton_only','conditional_ct']:
            ref=base.copy();ids=np.where(base['kind']=='solo',base['owner'],-2)
            ids[base['owner']==-1]=-1
            if variant=='conditional_ct':
                fresh=(ids==-2)&valid&(lookup>=.20)
                ids[fresh]=pred[fresh]
            ref['owner']=ids
            for policy,v in d.groupby('policy',sort=False):
                s=score_session(v.to_dict('records'),ref)
                scores_by.append(dict(session=sid,cohort=r['cohort'],method=variant,policy=policy,**s['metrics']))
    pd.DataFrame(scores_by).fillna(0).to_csv(OUT/(stage+'_witness_sensitivity.csv.gz'),index=False,
                                   compression={'method':'gzip','mtime':0})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['calibrate','dev','test']);a=p.parse_args()
    if a.stage=='calibrate':choose()
    else:evaluate(a.stage)
