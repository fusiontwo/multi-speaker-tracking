"""Separate transductive control on the previous 18 meetings. Preserve every frozen NSD output ID."""
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from common import BASE, CONFIG, OUT, SCRATCH, cohort, digest, read
from inventory import Memory, Obs, POLICIES, score, top, observations, load_features
from scoring import refs

METHODS=['immediate','acc_acoustic','acc_spatial','acc_combined','defer_combined']


def frozen_slots(sid,n):
    packet=read(BASE/'results/baseline_reanalysis/native_activity'/(sid+'.json'))
    assert packet['model']=='e17ed3e672e7b2430b0efe72dee44f871ff232061b1e4d20db9b85e9b9bf8360'
    assert packet['inputs']==read(OUT/'feature_receipts'/(sid+'.json'))['inputs']
    t=np.arange(n)+.5
    slots=[set() for _ in range(n)]
    for z in packet['segments']:
        for b in np.flatnonzero((t>=z['start'])&(t<z['end'])):
            slots[b].add(str(z['speaker']))
    return slots


def propose(feat,slots,method,rules):
    mode,n,guard,_=POLICIES[method];theta=rules['thresholds'][method]
    gallery={};pending=[];born=0;rows=[]
    for o in observations(feat,rules['detector']):
        b=o.block;active=slots[b]
        if o.branch==0 and active:
            if len(active)==1:
                k='E'+next(iter(active))
                if k not in gallery:gallery[k]=Memory(o)
                else:gallery[k].add(o)
            continue
        # No additional source is requested from an already two-active output. When NSD is silent only the mono query is eligible.
        if len(active)>=2 or (not active and o.branch==1):continue
        pending=[m for m in pending if b-m.last<=CONFIG['pending_ttl_s']]
        keys=sorted(gallery)
        def winner(query):
            i,v,runner=top(score(query.a,query.s,[gallery[k] for k in keys],mode))
            return (keys[i] if i>=0 else '',v,v-runner)
        key,v,margin=winner(o);event=dict(block=b,branch=o.branch,act='DEFER',key='',base='|'.join(sorted(active)),similarity=v)
        if key and v>=theta and not(guard and (v<theta+.035 or margin<.05)):
            if key not in {'E'+k for k in active}:
                event.update(act='REUSE',key=key)
                if key.startswith('N'):gallery[key].add(o)
        else:
            m=None
            if n==1:m=Memory(o)
            else:
                mem=[m for m in pending if m.last<b];ix,aff,_=top(score(o.a,o.s,mem,mode))
                if ix<0 or aff<theta-.055:pending.append(Memory(o))
                else:
                    trial=mem[ix];trial.add(o)
                    if trial.count>=n and trial.last-trial.first>=CONFIG['min_confirm_span_s']:
                        k2,sim2,dif=winner(trial)
                        if k2 and sim2>=theta:
                            if k2 not in {'E'+k for k in active} and (not guard or dif>=.05):
                                event.update(act='REUSE',key=k2);pending.remove(trial)
                        elif not guard or ((not k2 or sim2<=theta-.065) and trial.quality>=.59):
                            m=trial;pending.remove(trial)
            if m is not None:
                born+=1;k='N'+str(born);gallery[k]=m;event.update(act='NEW',key=k)
        rows.append(event)
    return rows


def evaluate(sid,slots,decisions):
    r=refs(sid);cov=r['coverage'];uem=r['uem'];n=len(cov)
    # For comparability with the original NSD analysis, fix the baseline-ID map from the full meeting for evaluation only.
    keys=sorted(set().union(*slots))
    truth=cov>=.20
    counts=np.array([truth[[b for b,s in enumerate(slots) if k in s and uem[b]]].sum(0) for k in keys])
    a,c=linear_sum_assignment(-counts);mapping={'E'+keys[i]:int(j) for i,j in zip(a,c) if counts[i,j]>0}
    anchor_ids=set(mapping.values());bound=dict(mapping);claimed=set(anchor_ids);src=set()
    for b,s in enumerate(slots):
        if not uem[b]:continue
        src.update((b,mapping['E'+k]) for k in s if 'E'+k in mapping and truth[b,mapping['E'+k]])
    total=Counter(queries=len(decisions),baseline_correct=len(src),reference_blocks=int(truth[uem].sum()),anchorless_people=len(r['first'])-len(anchor_ids))
    novelhits=set();logs=[]
    for d in decisions:
        b=d['block'];k=d['key'];y=int(r['owner'][b,d['branch']]);act=d['act']
        if not uem[b]:continue
        status='deferred'
        if act!='DEFER':
            if k.startswith('N') and k not in bound and y>=0 and y not in claimed:
                bound[k]=y;claimed.add(y)
            good=y>=0 and y==bound.get(k) and (b,y) not in src
            if good:
                total['good_additions']+=1;status='confirmed'
                if k.startswith('N'):novelhits.add(y)
            elif y==-2:
                total['unresolved_additions']+=1;status='unresolved'
            else:
                total['wrong_additions']+=1;status='incorrect'
            if act=='NEW':
                total['births']+=1;total['birth_'+status]+=1
            active_people={mapping.get('E'+x,-99) for x in slots[b]}
            if set(np.flatnonzero(truth[b]))==active_people and not good:total['changed_correct_block']+=1
        logs.append(dict(**d,source=y,status=status))
    total['novel_people_supported']=len(novelhits);total['original_labels_removed']=0
    # Separate certified and possible gain. Unresolved never counts as a confirmed additional source.
    total['net_resolved']=total['good_additions']-total['wrong_additions']
    total['net_pessimistic']=total['net_resolved']-total['unresolved_additions']
    return total,logs


def main(stage):
    rows=[r for r in cohort('test') if r['cohort']=='previous18']
    if stage=='blind':
        ds=[]
        for row in rows:
            sid=row['session'];feat=load_features(sid);slots=frozen_slots(sid,len(feat['vad']))
            for method in METHODS:
                ds.extend(dict(session=sid,policy=method,**d) for d in propose(feat,slots,method,read(OUT/'frozen_rules.json')))
        p=OUT/'anchor_blind.csv.gz';pd.DataFrame(ds).to_csv(p,index=False,compression={'method':'gzip','mtime':0})
        from common import save
        save(OUT/'anchor_seal.json',dict(decisions=digest(p),scope='offline NSD activity input, before source ownership scoring'))
    else:
        p=OUT/'anchor_blind.csv.gz';assert digest(p)==read(OUT/'anchor_seal.json')['decisions']
        data=pd.read_csv(p,keep_default_na=False);metrics=[];events=[]
        for (sid,name),v in data.groupby(['session','policy']):
            z,l=evaluate(sid,frozen_slots(sid,len(refs(sid)['owner'])),v.to_dict('records'))
            metrics.append(dict(session=sid,policy=name,**z));events.extend(dict(session=sid,policy=name,**a) for a in l)
        pd.DataFrame(metrics).fillna(0).to_csv(OUT/'anchor_metrics.csv',index=False)
        pd.DataFrame(events).to_csv(OUT/'anchor_events.csv.gz',index=False,compression={'method':'gzip','mtime':0})


if __name__=='__main__':
    import sys
    main(sys.argv[1])
