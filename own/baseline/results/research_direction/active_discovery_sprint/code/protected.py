"""Publish mono IDs on time; arbitrate only the speculative second waveform. No whole-meeting slot map."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from common import CONFIG,OUT,cohort,digest,read,save
from inventory import Inventory,Memory,POLICIES,load_features,observations,run,score,top
from scoring import rates,refs,score_session

ROOT=OUT/'protected_primary'
POLICIES_TO_RUN={'mono':('mono_immediate',False),'add_immediate':('immediate',False),'add_voice':('acc_acoustic',False),
                 'add_space':('acc_spatial',False),'add_combined':('acc_combined',False),'guard':('defer_combined',False),
                 'guard_merge':('defer_combined',True),'immediate_matched':('immediate',False)}
def freeze():
    save(ROOT/'design.json',dict(rules=digest(OUT/'frozen_rules.json'),source=digest(Path(__file__)),arms=POLICIES_TO_RUN,
           timing='Secondary study prompted by observed primary-activity damage. Frozen NOTSOFAR dev thresholds; no additional threshold tuning.',
           populations='36 dev, 18 historical and 111 extension, and all available 72 official training meetings transferred without fitting. All groups participated in historical annotated studies. Training meetings evaluated only after sealing their predictions.',
           metrics='Same prospective chronological source binding. Separately verify one-to-one immutable baseline primary IDs and exact times. Auxiliary pre-emption can still damage the official activity metric.'))

def protected(obs,base_events,policy,alias,theta):
    mode,minimum,guard,_=POLICIES[policy]
    engine=Inventory(mode,minimum,guard,theta)
    by_block={e['block']:e for e in base_events};registered={};auxiliary=set();result=[]
    for o in obs:
        if o.branch:
            e=engine.decide(o)
            if e['action']=='NEW':auxiliary.add(e['track'])
            result.append(e);continue
        engine.block=o.block;engine.active.clear()
        engine.pending=[m for m in engine.pending if o.block-m.last<=CONFIG['pending_ttl_s']]
        base=by_block[o.block];key=base['track']
        event=dict(block=o.block,branch=0,emit_s=float(o.block+1),action='',track=-1,support=1,reason='')
        if key in registered:
            e=engine.publish(o,event,registered[key],'REUSE','primary_locked')
        else:
            assert base['action']=='NEW'
            ids=sorted(auxiliary);rebind=-1
            if alias and ids:
                # Before the current primary is first published, an already public auxiliary voice may be reused.
                # Audio agreement on its own is required, and no primary handle can be displaced.
                mem=[engine.gallery[h] for h in ids]
                k,voice,gap=top(score(o.a,o.s,mem,'acoustic'));j,both,_=top(score(o.a,o.s,mem,'combined'))
                if k==j and voice>=max(.15,theta+.06) and voice-gap>=.06 and both>=theta:
                    rebind=ids[k]
            if rebind>=0:
                auxiliary.remove(rebind)
                e=engine.publish(o,event,rebind,'REUSE','merge_on_first_primary')
            else:e=engine.publish(o,event,-1,'NEW','primary_locked',Memory(o))
            registered[key]=e['track']
        result.append(e)
    assert len(set(registered.values()))==len(registered)
    return result

def population(stage):
    if stage=='train':return read(ROOT/'train_audio.json')
    return cohort(stage)

def blind_one(row):
    r=read(OUT/'frozen_rules.json');sid=row['session']
    obs=observations(load_features(sid),r['detector'])
    base=run(obs,'mono_immediate',r['thresholds']['mono_immediate'])
    standard=[e['block'] for e in base];dfs=[]
    for name,(p,alias) in POLICIES_TO_RUN.items():
        th=r['thresholds']['defer_combined' if name=='immediate_matched' else p]
        raw=base if name=='mono' else protected(obs,base,p,alias,th)
        primary=[v for v in raw if v['branch']==0]
        assert [v['block'] for v in primary]==standard
        mapping=set((a['track'],b['track']) for a,b in zip(base,primary))
        assert len(mapping)==len(set(a for a,b in mapping))==len(set(b for a,b in mapping))
        df=pd.DataFrame(raw)[['block','branch','emit_s','action','track','reason']].assign(policy=name)
        dfs.append(df)
    dest=ROOT/'blind'/row['split']/(sid+'.csv.gz');dest.parent.mkdir(parents=True,exist_ok=True)
    pd.concat(dfs).to_csv(dest,index=False,compression={'method':'gzip','mtime':0})
    return sid,digest(dest)

def blind(stage,workers):
    frozen=read(ROOT/'design.json');assert digest(Path(__file__))==frozen['source'] and digest(OUT/'frozen_rules.json')==frozen['rules']
    with ProcessPoolExecutor(workers) as ex:save(ROOT/(stage+'_blind_seal.json'),dict(ex.map(blind_one,population(stage))))

def score_one(row):
    sid=row['session'];stage=row['split'];path=ROOT/'blind'/stage/(sid+'.csv.gz')
    assert digest(path)==read(ROOT/(stage+'_blind_seal.json'))[sid]
    t=pd.read_csv(path);ref=refs(sid)
    mono=score_session(t[t.policy=='mono'].to_dict('records'),ref)
    out=[]
    for policy,g in t.groupby('policy'):
        res=score_session(g.to_dict('records'),ref,mono,details=True);aux=[e for e in res['logs'] if e['branch']==1]
        correct_novel=sum(e['birth_label']=='correct' and mono['first'].get(e['witness'],np.inf)>e['emit_s'] for e in aux)
        delta=set(res['credited'])-set(mono['credited'])
        n_unchanged=0;added_wrong=0;added_unknown=0;harm=set()
        for e in aux:
            if e['action']=='DEFER':continue
            b=e['block'];k=e['witness'];present={int(i) for i in np.flatnonzero(ref['coverage'][b]>=.20)}
            before={y for y in present if (b,y) in mono['credited']}
            # Baseline was completely correct on every reference identity in this singleton and emitted one ID.
            if len(present)==1 and before==present:
                n_unchanged+=1
                if k==-2:added_unknown+=1
                else:added_wrong+=1
                harm.add(b)
        out.append(dict(session=sid,cohort=row['cohort'],room=row['room'],policy=policy,aux_early=correct_novel,
           preemption_damaged=len(mono['credited']-res['credited']),blocks_with_added_ids_on_correct_singleton=len(harm),
           additions_on_correct_singleton=n_unchanged,addition_unknown=added_unknown,addition_resolved_redundant=added_wrong,
           primary_alias=int((g.reason=='merge_on_first_primary').sum()),**res['metrics']))
    return out

def evaluate(stage,workers):
    with ProcessPoolExecutor(workers) as ex:blocks=list(ex.map(score_one,population(stage)))
    t=pd.DataFrame([v for x in blocks for v in x]).fillna(0)
    t.to_csv(ROOT/(stage+'_metrics.csv'),index=False);rows=[]
    for (co,p),z in t.groupby(['cohort','policy']).sum(numeric_only=True).iterrows():
        rows.append(dict(cohort=co,policy=p,**rates(z),**z.to_dict()))
    pd.DataFrame(rows).to_csv(ROOT/(stage+'_summary.csv'),index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['freeze','blind','score']);p.add_argument('--split',default='dev');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.job=='freeze':freeze()
    elif a.job=='blind':blind(a.split,a.workers)
    else:evaluate(a.split,a.workers)
