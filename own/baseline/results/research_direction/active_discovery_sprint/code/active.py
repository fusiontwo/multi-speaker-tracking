"""Compute additional evidence only on the union of actually requested events.

Provisional candidate assignments are independent of publication. Every 15 s a
group closes, then fixed/uncertainty selection can review one pending decision.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd
from common import CONFIG, HERE, OUT, SCRATCH, cohort, digest, read, save
from inventory import load_features, Memory, Obs
from verify_spatial import Verifier

BASES=['immediate_at_defer','defer_combined']
VARIANTS=['none','fixed_spatial','uncertain_spatial','fixed_joint','uncertain_joint','uncertain_extra_acoustic']
PERIOD=CONFIG['verification_period_s']


def profiles(events,feat):
    memory={};result=[];periods=defaultdict(list)
    for ix,e in enumerate(events):
        b,j=int(e['block']),int(e['branch']);k=int(e['track']);o=Obs(b,j,feat['acoustic'][b,j],feat['spatial'][b,j],
                    float(feat['vad'][b,j]),int(feat['angle'][b,j]))
        # Store only the pre-decision public prototype table that the proposal engine made from earlier emitted observations.
        keys=list(memory)
        aa=np.stack([memory[key].a for key in keys]) if keys else np.empty((0,len(o.a)),dtype='float32')
        ss=np.stack([memory[key].s for key in keys]) if keys else np.empty((0,len(o.s)),dtype='float32')
        ac=aa@o.a;sp=ss@o.s
        disagree=bool(len(keys)>1 and np.argmax(ac)!=np.argmax(sp))
        margin=e['margin']
        eligible=(e['action']=='NEW' or (e['action']=='REUSE' and (disagree or margin<.12)))
        priority=(1 if e['action']=='NEW' else 0)+.35*disagree-.5*min(1.,margin)-.2*abs(e['sim']-.10)
        if eligible:periods[b//PERIOD].append(ix)
        result.append(dict(ac=aa,sp=ss,keys=keys,o=o,priority=priority))
        if e['action']!='DEFER':
            if k not in memory:memory[k]=Memory(o)
            else:memory[k].add(o)
    return result,periods


def schedule(periods,profile,fixed,stride):
    choices={}
    for epoch,candidates in sorted(periods.items()):
        if epoch%stride:continue
        idx=candidates[0] if fixed else max(candidates,key=lambda i:(profile[i]['priority'],-i))
        choices[idx]=epoch
    return choices


def confidence(e,p,measure):
    new=e['action']=='NEW';keys=p['keys'];k=int(e['track']);o=p['o']
    sp=p['sp']@measure['sp']
    existing=float(sp.max()) if len(sp) else 0.
    spatial=float(.65*measure['strength']+.35*((1-existing) if new else sp[keys.index(k)]))
    if measure['ac'] is None:return spatial,None,None
    ac=p['ac']@measure['ac']
    sim=float(ac.max()) if len(ac) else -1.
    target=float(o.a@measure['ac'])
    identity=(1-sim)/2 if new else (float(ac[keys.index(k)])+1)/2
    acoustic=.55*identity+.45*(target+1)/2
    return spatial,acoustic,.45*spatial+.55*acoustic


def collect_one(row):
    stage=row['split'];sid=row['session'];feat=load_features(sid)
    raw=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
    receipt=read(OUT/(stage+'_blind_receipt.json'))
    assert digest(OUT/'blind'/stage/(sid+'.csv.gz'))==next(x['sha256'] for x in receipt['sessions'] if x['session']==sid)
    cache={};rows=[]
    with TemporaryDirectory(dir=SCRATCH) as tmp:
        t0=perf_counter();verifier=Verifier(tmp);startup=perf_counter()-t0
        for base in BASES:
            events=raw[raw.policy==base].to_dict('records')
            p,epochs=profiles(events,feat)
            for fixed in [True,False]:
                chosen=schedule(epochs,p,fixed,1)
                for ix,ep in chosen.items():
                    e=events[ix];b=int(e['block']);j=int(e['branch']);key=(b,j)
                    if key not in cache:
                        # Two actual timed kernels: plain three-mic observation and the spatial+embedding observation.
                        spatial=verifier.observe(row,b,int(e['angle']),False)
                        joint=verifier.observe(row,b,int(e['angle']),True)
                        assert np.array_equal(joint['sp'],spatial['sp']) and abs(spatial['strength']-joint['strength'])<1.e-9
                        cache[key]=spatial,joint
                    sp,joint=cache[key];s,a,combined=confidence(e,p[ix],joint)
                    rows.append(dict(session=sid,base=base,selection='fixed' if fixed else 'uncertain',
                        ix=ix,epoch=ep,block=b,branch=j,original=e['action'],spatial=s,extra_acoustic=a,joint=combined,
                        direction_support=sp['strength'],spatial_s=sp['seconds'],joint_s=joint['seconds'],scheduled=len(chosen),
                        resident_init_s=startup))
    return rows


def run(stage,workers):
    if stage=='test':
        from design import verify
        verify()
    rows=cohort(stage)
    if stage=='dev':
        valid=set(read(OUT/'frozen_rules.json')['calibration_sessions']);rows=[r for r in rows if r['session'] in valid]
    with ProcessPoolExecutor(workers) as pool:result=list(pool.map(collect_one,rows))
    tab=pd.DataFrame([x for v in result for x in v]);tab.to_csv(OUT/(stage+'_verification_requests.csv.gz'),index=False,compression={'method':'gzip','mtime':0})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();run(a.split,a.workers)
