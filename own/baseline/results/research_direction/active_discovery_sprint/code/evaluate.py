"""Score sealed decisions. Store denominators, unresolved births, deadline failures and paired harm."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from common import OUT, SCRATCH, cohort, digest, read, save
from scoring import rates,refs,score_session
from inventory import load_features


def per_session(row):
    sid=row['session'];stage=row['split']
    f=OUT/'blind'/stage/(sid+'.csv.gz')
    r=read(OUT/(stage+'_blind_receipt.json'))
    assert next(a['sha256'] for a in r['sessions'] if a['session']==sid)==digest(f)
    d=pd.read_csv(f);ref=refs(sid)
    mono=score_session(d[d.policy=='mono_immediate'].to_dict('records'),ref)
    feats=load_features(sid);rules=read(OUT/'frozen_rules.json')
    alt=feats['available']&(feats['detect']>=rules['detector'])
    pos=ref['concurrent'];uem=ref['uem'];pri=feats['vad'][:,0]>=.5
    pred=alt&uem;truth=pos&uem
    solo=(ref['coverage'].max(1)>=.55)&((ref['coverage']>.10).sum(1)==1)&uem
    witness=(ref['ct_corr'][:,0]>=.35)&(ref['ct_margin'][:,0]>=.08)
    eval_ct=solo&witness
    distinct=(ref['owner'][:,0]>=0)&(ref['owner'][:,1]>=0)&(ref['owner'][:,0]!=ref['owner'][:,1])
    known_both=(ref['owner'][:,0]>=0)&(ref['owner'][:,1]>=0)
    det=dict(seconds=int(uem.sum()),actual=int(truth.sum()),secondary=int(pred.sum()),hits=int((pred&truth).sum()),
             false_alarms=int((pred&~truth).sum()),raw_speech=int((pri&uem).sum()),
             reference_speech=int((ref['any_voice']&uem).sum()),raw_speech_hits=int((pri&ref['any_voice']&uem).sum()),
             secondary_both_witnessed=int((pred&known_both).sum()),secondary_distinct_sources=int((pred&distinct).sum()),
             secondary_distinct_overlap=int((pred&distinct&truth).sum()),ct_control_eligible=int(solo.sum()),
             ct_control_resolved=int(eval_ct.sum()),ct_control_right=int(((ref['ct_top'][:,0]==ref['coverage'].argmax(1))&eval_ct).sum()))
    common={k:row[k] for k in ['session','room','cohort','split']}
    tall=[];people=[];births=[];events_to_track=[]
    for name,v in d.groupby('policy',sort=False):
        s=score_session(v.to_dict('records'),ref,mono,details=name in ['immediate','defer_combined','acc_acoustic','acc_combined','acc_spatial','mono_immediate'])
        label=dict(**common,policy=name);tall.append(dict(**label,**s['metrics']))
        people.extend(dict(**label,**a) for a in s['people'])
        for b,j,k,y,kind,t in s['births']:
            not_in_mono=y>=0 and mono['first'].get(y,float('inf'))>t
            births.append(dict(**label,block=b,branch=j,track=k,reference=y,first_status=kind,emit_s=t,
                               target_unregistered_by_mono=not_in_mono,time_since_first=(t-ref['first'][y] if y>=0 else None)))
        for x in s['logs']:
            if name in ['defer_combined','acc_acoustic','immediate','mono_immediate']:
                events_to_track.append(dict(policy=name,block=x['block'],branch=x['branch'],track=x['track'],action=x['action'],
                                            witness=x['witness'],evidence=x['witness_type'],correct=x['correct'],birth=x['birth_label']))
    q=OUT/'scored'/stage/(sid+'.csv.gz');q.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(events_to_track).to_csv(q,index=False,compression={'method':'gzip','mtime':0})
    return tall,people,births,dict(**common,**det)


def aggregate(table):
    rows=[]
    for (co,p),v in table.groupby(['cohort','policy']):
        sums=v.select_dtypes(include='number').fillna(0).sum().to_dict()
        rows.append(dict(cohort=co,policy=p,meetings=len(v),**rates(sums),**sums))
    return pd.DataFrame(rows)


def main(stage,workers):
    with ProcessPoolExecutor(workers) as pool:result=list(pool.map(per_session,cohort(stage)))
    metrics=pd.DataFrame([v for a,_,_,_ in result for v in a]).fillna(0)
    for key,tab in [('metrics_by_meeting',metrics),('summary',aggregate(metrics)),
                    ('people',pd.DataFrame([v for _,a,_,_ in result for v in a])),
                    ('births',pd.DataFrame([v for _,_,a,_ in result for v in a])),
                    ('discovery',pd.DataFrame([a for _,_,_,a in result]))]:
        path=OUT/(stage+'_'+key+('.csv.gz' if key in ['people','births'] else '.csv'))
        tab.to_csv(path,index=False,compression={'method':'gzip','mtime':0} if path.suffix=='.gz' else None)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();main(a.split,a.workers)
