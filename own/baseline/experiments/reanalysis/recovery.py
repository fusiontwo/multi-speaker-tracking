"""Offline paired recovery of reference turns, with one action per crop in budget replay."""
from collections import Counter,defaultdict
import json
from time import perf_counter

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from evaluation.io import read_jsonl,digest
from experiments.four_array_validation import words
from experiments.reanalysis.census import OUT,read
from experiments.reanalysis.observations import ARC,MANIFEST,interval
from experiments.spatial_channel_budget import multiple_choice_oracle,observed_pareto
from experiments.spatial_session_budget import ordered_selection


def references(s,clip):
    lo=clip['start'];hi=lo+clip['duration']
    chunks=defaultdict(list)
    for u in s['utterances']:
        if u['start']>=hi-1.e-6 or u['end']<=lo:
            continue
        key=str(u['speaker']);uid=u['utterance_id']
        if s['dataset']=='libricss':
            chunks[key].extend((u['start'],uid,w) for w in words(u['text']))
        else:
            for token,a,b in u['word_timing'] or []:
                if lo<=(a+b)/2<hi:
                    chunks[key].extend((a,uid,w) for w in words(token))
    for k in chunks:
        chunks[k].sort(key=lambda x:x[0])
    assert {k:' '.join(w for _,_,w in v) for k,v in chunks.items()}==clip['ref']
    return chunks


def records(clip,chunks,action,p):
    rows=[]
    for spk,slot in p['score']['assignment']:
        h=p['hyp'].get(slot,'').split()
        if spk is None:
            rows.append(dict(utterance_id=None,speaker=None,slot=slot,words=0,I=len(h),D=0,S=0,correct=0,hyp=' '.join(h)))
            continue
        seq=chunks[spk];ref=[t[2] for t in seq]
        owners=[t[1] for t in seq]
        per={u:dict(I=0,D=0,S=0,correct=0,hyp=[]) for u in owners}
        for tag,a,b,c,d in Levenshtein.opcodes(ref,h):
            if tag=='insert':
                # At an inter-turn boundary the insertion belongs to the next reference token.
                entry=per[owners[min(a,len(owners)-1)]]
                entry['I']+=d-c
                entry['hyp'].extend(h[c:d])
            else:
                for k in range(a,b):
                    v=per[owners[k]]
                    v[{'equal':'correct','delete':'D','replace':'S'}[tag]]+=1
                    if tag!='delete':
                        v['hyp'].append(h[c+k-a])
        for uid,v in per.items():
            v['hyp']=' '.join(v['hyp'])
            rows.append(dict(utterance_id=uid,speaker=spk,slot=slot,words=owners.count(uid),**v))
    assert sum(r['I']+r['D']+r['S'] for r in rows)==p['score']['errors']
    for r in rows:
        r.update(case=clip['case'],dataset=clip['dataset'],session=clip['session'],recording=clip['recording'],
                 action=action,group=clip['group'],crop_start=clip['start'],crop_end=clip['start']+clip['duration'])
        r['edits']=r['I']+r['D']+r['S']
    return rows


def ledger():
    sessions={(s['dataset'],s['session']):s for s in read_jsonl(MANIFEST)}
    pred=[];cost=[]
    for i in range(36):
        src=ARC/'arraydps/meetings'/f'case_{i:02d}'
        array=read(src/'score.json')
        clip=read(OUT/'matched'/f'{i:02}_spatial.json')
        assert digest(src/'score.json')==clip['key']['paired'] and digest(src/'separator/run.json')==array['receipt']
        assert read(src/'separator/run.json')['prior_parameter_graph']=='release'
        chunks=references(sessions[clip['dataset'],clip['session']],clip)
        actions=clip['actions'].copy()
        actions['arraydps']=array['scores']['oracle']
        mca=read(OUT/'matched'/f'{i:02}_mca.json')
        assert mca['input_pcm_sha256']==clip['input_pcm_sha256']
        session=sessions[clip['dataset'],clip['session']]
        rec=next(r for r in session['recordings'] if r['recording']==clip['recording'])
        assert [digest(f) for f in rec['audio_paths']]==mca['source_hashes']
        actions.update(mca['actions'])
        for action,p in actions.items():
            rows=records(clip,chunks,action,p)
            file=(src/'score.json' if action=='arraydps' else OUT/'matched'/f"{i:02}_{'mca' if action=='mca' else 'spatial'}.json")
            for r in rows:
                r['source']=str(file)
                r['checkpoint']=(read(src/'separator/run.json')['checkpoint_sha256'] if action=='arraydps' else
                                 mca['model'] if action=='mca' else clip['key']['model'] if action=='spatialnet' else clip['key']['asr'])
            pred.extend(rows)
            if action=='arraydps':
                runtime=p['asr_seconds']+array['sampler']['sampling_and_postfilter_seconds']+array['preprocessing']
                peak=array['sampler']['peak_gpu_memory_bytes']
            elif action=='mca':
                runtime=None  # Full-session front end and crop-only decoding have different units.
                peak=mca['peak_separator_bytes']
            else:
                runtime=clip['io_seconds']+p['recognition_seconds']+(p['additional_separator_seconds'] or 0.)
                peak=clip['peak_separator_bytes'] if action=='spatialnet' else None
            conf=[v['logprob'] for v in actions['raw']['segments']['0']]
            cost.append(dict(case=i,dataset=clip['dataset'],group=clip['group'],action=action,words=p['score']['length'],
                             errors=p['score']['errors'],seconds=runtime,RTF=runtime/clip['duration'] if runtime else None,
                             peak_separator_bytes=peak,FLOPs=None,raw_conf=np.mean(conf) if conf else -np.inf,
                             quality=clip['quality'],feature_s=clip['quality_seconds'],clip_seconds=clip['duration'],
                             full_meeting_s=mca['full_meeting_seconds'] if action=='mca' else None,
                             asr_seconds=p.get('recognition_seconds',p.get('asr_seconds'))))
    p=pd.DataFrame(pred)
    p[p.utterance_id.isna()].to_csv(OUT/'unassigned_insertions.csv',index=False)
    p=p.dropna(subset=['utterance_id'])
    base=p[p.action.eq('raw')][['case','utterance_id','hyp','edits']].rename(columns={'hyp':'before','edits':'before_edits'})
    p=p.merge(base,on=['case','utterance_id'],validate='many_to_one')
    u=pd.read_csv(OUT/'utterances.csv.gz')
    p=p.merge(u[['dataset','session','utterance_id','ground_truth_speaker','start','end','duration','speaker_total_duration',
                 'total_speakers','concurrent_speakers','overlap_ratio','prediction','predicted_speaker','utterance_miss',
                 'speaker_miss','actionability']],on=['dataset','session','utterance_id'],validate='many_to_one')
    assert (p.ground_truth_speaker.astype(str)==p.speaker.astype(str)).all()
    p['WER']=p.edits/p.words
    p['recovery_success']=p.before_edits.gt(0)&p.edits.eq(0)
    p['damage']=p.before_edits.eq(0)&p.edits.gt(0)
    p['false_recovery']=p.before_edits.gt(0)&p.hyp.ne(p.before)&p.edits.gt(0)
    p['partial_clip']=(p.start.lt(p.crop_start-1.e-6)|p.end.gt(p.crop_end+1.e-6))
    p.to_csv(OUT/'matched_turns.csv.gz',index=False)
    c=pd.DataFrame(cost)
    g=p.groupby(['case','action']).agg(gain=('recovery_success','sum'),damage=('damage','sum'),
            false=('false_recovery','sum'),initial_errors=('before_edits',lambda x:(x>0).sum()),turns=('utterance_id','size')).reset_index()
    c=c.merge(g,validate='one_to_one',on=['case','action'])
    c.to_csv(OUT/'matched_cost.csv',index=False)
    keys=['dataset','session','case','utterance_id','ground_truth_speaker','utterance_miss','before_edits']
    p.pivot(index=keys,columns='action',values='recovery_success').to_csv(OUT/'success_matrix.csv')
    return c


def budgets(c):
    rows=[]
    names=['channel1','spatialnet']
    for dataset,part in c.groupby('dataset'):
        mat=lambda key:part.pivot(index='case',columns='action',values=key)[names].to_numpy()
        raw=part[part.action=='raw'].sort_values('case')
        times=mat('seconds');gains=mat('gain');damages=mat('damage');false=mat('false')
        # Charge all feature extraction for all nonzero budgets. Oracle admission sees realized costs.
        feature=raw.feature_s.sum()
        for fraction in [0,.1,.25,.5,.75,1]:
            limit=fraction*times.max(1).sum()
            cap=limit+feature+.1 if fraction else 0.
            for policy in ['fixed channel 1','full array','quality','confidence','random','oracle fixed channel 1',
                           'oracle fixed full array','oracle dynamic']:
                for seed in (range(50) if policy=='random' else [2026]):
                    start=perf_counter()
                    if not fraction:
                        pairs=[]
                    elif policy.startswith('oracle'):
                        js=[0,1] if policy=='oracle dynamic' else [0] if policy.endswith('channel 1') else [1]
                        sols=multiple_choice_oracle(times[:,js],gains[:,js],damages[:,js],limit)
                        pairs=[(i,js[j]) for i,j in sols]
                    else:
                        k=len(raw);order=np.arange(k)
                        actions=np.zeros(k,dtype=int) if policy=='fixed channel 1' else np.ones(k,dtype=int)
                        if policy=='quality':
                            actions=(raw.quality.to_numpy()<=0).astype(int)
                            order=np.argsort(-np.abs(raw.quality.to_numpy()),kind='stable')
                        elif policy=='confidence':
                            order=np.argsort(raw.raw_conf.to_numpy(),kind='stable')
                        elif policy=='random':
                            rng=np.random.default_rng(seed)
                            order=rng.permutation(k);actions=rng.integers(0,2,k)
                        picks=ordered_selection(order,times[np.arange(k),actions],limit)
                        pairs=[(i,actions[i]) for i in picks]
                    selector=perf_counter()-start
                    amount=sum(times[i,j] for i,j in pairs)+(feature if fraction else 0.)
                    if fraction and not policy.startswith('oracle'):
                        amount+=selector
                    assert amount<=cap+1.e-6
                    gain=sum(gains[i,j] for i,j in pairs);damage=sum(damages[i,j] for i,j in pairs)
                    f=sum(false[i,j] for i,j in pairs)
                    rows.append(dict(dataset=dataset,policy=policy,seed=seed,fraction=fraction,budget_s=cap,
                                charged_additional_seconds=amount,selector_s=selector,base_s=raw.seconds.sum(),
                                recovered_activity=gain,damage_utterances=damage,false_changed=f,net=gain-damage,
                                recall=gain/raw.initial_errors.sum(),precision=gain/(gain+f) if gain+f else None,
                                net_per_second=(gain-damage)/amount if amount else None,
                                selected=json.dumps([[int(raw.iloc[i]['case']),names[j]] for i,j in pairs])))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'compute_policies.csv.gz',index=False)
    df['oracle']=df.policy.str.startswith('oracle')
    pd.DataFrame([r for _,g in df.groupby(['dataset','oracle']) for r in observed_pareto(g.to_dict('records'))]).to_csv(OUT/'pareto.csv',index=False)


if __name__=='__main__':
    budgets(ledger())
