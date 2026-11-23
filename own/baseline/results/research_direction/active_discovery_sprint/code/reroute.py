"""Inspect a provisional identity and actually reroute, split, veto or reuse it with a second microphone view.

Supplemental experiment after the primary frozen-policy evaluation. Re-observe only scheduled blocks
because archived confidence scalars cannot identify the closest competing public voice.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from active import PERIOD
from common import OUT,SCRATCH,cohort,read,save,digest
from inventory import Memory,Obs,load_features
from scoring import rates,refs,score_session
from verify_spatial import Verifier

ROOT=OUT/'identity_reroute'
BASE='immediate_at_defer'
GRID=[-.05,.05,.15,.25]
METHODS=['veto','reroute']
def participants(stage):
    good=set(read(OUT/'frozen_rules.json')['calibration_sessions'])
    return [r for r in cohort(stage) if stage=='test' or r['session'] in good]

def acquire(row):
    sid=row['session'];stage=row['split']
    requests=pd.read_csv(OUT/(stage+'_verification_requests.csv.gz'))
    q=requests[(requests.session==sid)&(requests.base==BASE)]
    f=load_features(sid);ids=[];voice=[];location=[];strength=[];wall=[]
    with TemporaryDirectory(dir=SCRATCH) as tmp:
        service=Verifier(tmp)
        for v in q.drop_duplicates('ix').itertuples():
            t=service.observe(row,v.block,int(f['angle'][v.block,v.branch]),True)
            ids.append(v.ix);voice.append(t['ac']);location.append(t['sp']);strength.append(t['strength']);wall.append(t['seconds'])
    # Small sufficient statistics permit replay without repeating any array read or acoustic model call.
    target=ROOT/'observations'/(sid+'.npz');target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,ix=ids,voice=np.array(voice,dtype='float32'),space=np.array(location,dtype='float32'),
                        strength=strength,wall=wall)
    return sid,digest(target)

def choose(o,voices,spaces,pay,threshold):
    cross=float(o.a@pay['voice'])
    if cross<.05 or pay['strength']<.35:return 'DEFER',-1
    if not len(voices):return 'NEW',-1
    a=voices@o.a;b=voices@pay['voice']
    s=.5*((spaces@o.s)+(spaces@pay['space']))
    joint=.5*(a+b)+.07*(2*s-1)
    key=int(joint.argmax());second=np.sort(joint)[-2] if len(joint)>1 else -1
    if min(a[key],b[key])>=threshold and joint[key]-second>=.05:return 'REUSE',key
    if max(a.max(),b.max())<threshold-.04 and cross>=.14:return 'NEW',-1
    return 'DEFER',-1

def program(events,f,paid,kind,threshold,deadline):
    pub=[];links={};out=[];block=-1;active=set();changes=[]
    service={events[i]['block']//PERIOD:min(deadline,q['wall']) for i,q in paid.items()}
    for i,e0 in enumerate(events):
        e=e0.copy();b=int(e['block']);j=int(e['branch']);k=int(e['track'])
        end=min(len(f['vad']),(b//PERIOD+1)*PERIOD)
        e['emit_s']=end+service.get(b//PERIOD,0)
        if b!=block:active=set();block=b
        if e['action']=='DEFER':
            out.append(e);continue
        o=Obs(b,j,f['acoustic'][b,j],f['spatial'][b,j],float(f['vad'][b,j]),int(f['angle'][b,j]))
        bucket=links.get(k,[])
        existing=max(bucket,key=lambda h:float(pub[h].a@o.a)) if bucket else -1
        original='REUSE' if existing>=0 else 'NEW'
        act=original;key=existing
        if i in paid and paid[i]['wall']<=deadline and kind!='pass':
            V=np.array([m.a for m in pub]);S=np.array([m.s for m in pub])
            a,h=choose(o,V,S,paid[i],threshold)
            if kind=='veto' and (a!=original or (a=='REUSE' and h!=existing)):
                act,key='DEFER',-1
            else:act,key=a,h
        if kind!='pass' and act=='REUSE' and key in active:act,key='DEFER',-1
        if act=='NEW':key=len(pub);pub.append(Memory(o))
        elif act=='REUSE':pub[key].add(o)
        if act!='DEFER':
            if key not in bucket:links.setdefault(k,[]).append(key)
            active.add(key)
        if i in paid:
            changes.append(dict(ix=i,block=b,branch=j,before=original,after=act,changed_id=(act==original=='REUSE' and key!=existing),
                               released=end,late=paid[i]['wall']>deadline))
        e.update(action=act,track=key,reason='two_view_'+kind);out.append(e)
    return out,changes

def session_data(row):
    sid=row['session'];stage=row['split']
    raw=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
    ev=raw[raw.policy==BASE].to_dict('records')
    q=pd.read_csv(OUT/(stage+'_verification_requests.csv.gz'));q=q[(q.session==sid)&(q.base==BASE)]
    target=ROOT/'observations'/(sid+'.npz');assert digest(target)==read(ROOT/(stage+'_observation_seal.json'))[sid]
    with np.load(target) as obs:
        data={int(i):{z:obs[z][j] for z in ['voice','space','strength','wall']} for j,i in enumerate(obs['ix'])}
    sel={k:{i:data[i] for i in v.ix} for k,v in q.groupby('selection')}
    return ev,load_features(sid),sel,raw

def fit_one(row):
    ev,f,sel,_=session_data(row);g=refs(row['session']);out=[]
    deadline=read(OUT/'frozen_gate.json')['deadline_seconds']
    for method,th in [('pass',0.)]+[(p,t) for p in METHODS for t in GRID]:
        trace,_=program(ev,f,sel['uncertain'],method,th,deadline)
        z=score_session(trace,g)['metrics']
        out.append(dict(policy=method,threshold=th,**z))
    return out

def fit(workers):
    with ProcessPoolExecutor(workers) as ex:rows=list(ex.map(fit_one,participants('dev')))
    d=pd.DataFrame([x for out in rows for x in out]).fillna(0)
    grid=[]
    for (p,t),z in d.groupby(['policy','threshold']).sum(numeric_only=True).iterrows():
        grid.append(dict(policy=p,threshold=t,correct=z.birth_correct,confirmed_false=z.get('birth_duplicate',0)+z.get('birth_silence',0),
                    **rates(z)))
    grid=pd.DataFrame(grid);grid.to_csv(ROOT/'dev_grid.csv',index=False)
    base=grid[grid.policy=='pass'].iloc[0];selected={}
    for p in METHODS:
        v=grid[grid.policy==p].copy()
        admissible=v[(v.recall30>=base.recall30-.05)&(v.correct>=base.correct)]
        chosen=(admissible if len(admissible) else v).sort_values(['confirmed_false','correct','recall30','threshold'],ascending=[True,False,False,True]).iloc[0]
        selected[p]=dict(threshold=float(chosen.threshold),development_constraints_met=bool(len(admissible)))
    save(ROOT/'rules.json',dict(policies=selected,source=digest(Path(__file__)),grid=digest(ROOT/'dev_grid.csv'),
            deadline_s=read(OUT/'frozen_gate.json')['deadline_seconds'],
            selection='Use fixed eager requests. On 13 dev meetings select lowest confirmed false count subject to no fewer correct births and at most 5 pp 30-second recall loss. Preserve all variants and any qualification failure.'))

def blind_one(row):
    ev,f,sel,_=session_data(row);sid=row['session'];rules=read(ROOT/'rules.json')
    assert rules['source']==digest(Path(__file__))
    outs=[];edits=[]
    for selection,paid in sel.items():
        for p,th in [('pass',0.)]+[(k,v['threshold']) for k,v in rules['policies'].items()]:
            trace,chg=program(ev,f,paid,p,th,rules['deadline_s'])
            outs.append(pd.DataFrame(trace)[['block','branch','emit_s','action','track']].assign(method=p,selection=selection))
            edits.extend(dict(method=p,selection=selection,session=sid,**a) for a in chg)
    target=ROOT/'blind'/row['split']/(sid+'.csv.gz');target.parent.mkdir(parents=True,exist_ok=True)
    pd.concat(outs).to_csv(target,index=False,compression={'method':'gzip','mtime':0})
    return dict(session=sid,sha256=digest(target)),edits

def blind(stage,workers):
    with ProcessPoolExecutor(workers) as ex:res=list(ex.map(blind_one,participants(stage)))
    save(ROOT/(stage+'_blind_seal.json'),{r['session']:r['sha256'] for r,_ in res})
    pd.DataFrame([e for _,es in res for e in es]).to_csv(ROOT/(stage+'_actions.csv.gz'),index=False,compression={'method':'gzip','mtime':0})

def evaluate(stage):
    sealed=read(ROOT/(stage+'_blind_seal.json'));rows=[]
    for row in participants(stage):
        s=row['session'];path=ROOT/'blind'/stage/(s+'.csv.gz');assert digest(path)==sealed[s]
        ref=refs(s);t=pd.read_csv(path)
        ev,f,sel,raw=session_data(row);mono=score_session(raw[raw.policy=='mono_immediate'].to_dict('records'),ref)
        for (method,selection),d in t.groupby(['method','selection']):
            z=score_session(d.to_dict('records'),ref,mono)['metrics'];paid=sel[selection]
            if method=='pass':
                assert z['new']==score_session(ev,ref)['metrics']['new']
            rows.append(dict(session=s,room=row['room'],cohort=row['cohort'],policy=method,selection=selection,
                   service_s=sum(v['wall'] for v in paid.values()),requests=len(paid),**z))
    t=pd.DataFrame(rows).fillna(0);t.to_csv(ROOT/(stage+'_metrics.csv'),index=False);out=[]
    for (co,p,s),z in t.groupby(['cohort','policy','selection']).sum(numeric_only=True).iterrows():
        out.append(dict(cohort=co,policy=p,selection=s,**rates(z),correct=z.birth_correct,duplicate=z.get('birth_duplicate',0),
                  silence=z.get('birth_silence',0),unresolved=z.get('birth_unresolved',0),new=z.new,service_s=z.service_s,requests=z.requests))
    pd.DataFrame(out).to_csv(ROOT/(stage+'_summary.csv'),index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['acquire','fit','blind','score']);p.add_argument('--split',default='dev');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if a.job=='acquire':
        with ProcessPoolExecutor(a.workers) as ex:save(ROOT/(a.split+'_observation_seal.json'),dict(ex.map(acquire,participants(a.split))))
    elif a.job=='fit':fit(a.workers)
    elif a.job=='blind':blind(a.split,a.workers)
    else:evaluate(a.split)
