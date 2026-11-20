"""Reference-free candidate/action generation and retrospective budget trace replay.

No GT boundaries, overlap labels, or speaker identities are used to choose actions.
Ground truth is used ONLY in the evaluation after policy decisions have been made.
"""
import argparse
import json
import time
import numpy as np
import pandas as pd
import soundfile as sf
from .common import ROOT,dump,provenance
from .models import Models
from .metrics import errors,cpwer
from .real import match_words

def generate():
    model=Models(diarize=False);scenes={s['id']:s for s in json.loads((ROOT/'data/icsi/scenes.json').read_text())}
    for path in sorted((ROOT/'results/real').glob('*_baseline.json')):
        base=json.loads(path.read_text())
        if 'rows' not in base:continue
        dest=ROOT/'results/deployable'/f'{base["scene"]}.json'
        if dest.exists():continue
        x,sr=sf.read(scenes[base['scene']]['audio'],dtype='float32',always_2d=True);rows=[]
        for j,s in enumerate(base['gss_segments']):
            clip=x[int(s['start']*sr):int(s['end']*sr)]
            t=time.perf_counter();energy=np.mean(clip**2,axis=0);ch=int(energy.argmax());select=time.perf_counter()-t
            r=model.transcribe(clip[:,ch]);r['seconds']+=select
            for w in r['words']:w['start']+=s['start'];w['end']+=s['start'];w['speaker']=s['speaker']
            rows.append(dict(index=j,channel=ch,start=s['start'],end=s['end'],speaker=s['speaker'],
                baseline_confidence=s['asr']['avg_logprob'],energy=float(energy[ch]),action=r))
        dump(dest,dict(scene=base['scene'],rows=rows,provenance=provenance({'action':'raw max-energy channel ASR; same predicted segment, same ASR model','oracle':False})))
        print('deployable actions',base['scene'],len(rows),flush=True)

def evaluate():
    scenes={s['id']:s for s in json.loads((ROOT/'data/icsi/scenes.json').read_text())};allrows=[]
    for path in sorted((ROOT/'results/deployable').glob('*.json')):
        a=json.loads(path.read_text());base=json.loads((ROOT/'results/real'/f'{a["scene"]}_baseline.json').read_text());scene=scenes[a['scene']]
        candidates=a['rows'];old=base['gss_segments'];n=len(candidates);cost=np.array([r['action']['seconds'] for r in candidates]);basecost=base['baseline_seconds']
        ref=scene['segments'];baseline_success={r['id']:r['gss']['success'] for r in base['rows']}
        for ratio in [1.,1.1,1.25,1.5,2.,3.,5.]:
          budget=basecost*(ratio-1)
          for policy in ['chronological','random','low_confidence','low_energy']:
            for seed in range(30 if policy=='random' else 1):
                t=time.perf_counter()
                if policy=='random':order=np.random.default_rng(seed).permutation(n)
                elif policy=='low_confidence':order=np.argsort([r['baseline_confidence'] for r in candidates],kind='stable')
                elif policy=='low_energy':order=np.argsort([r['energy'] for r in candidates],kind='stable')
                else:order=np.arange(n)
                schedule=time.perf_counter()-t;spent=min(schedule,budget);chosen=set();partial=0.
                # Fixed ordering, run until deadline; cannot skip expensive jobs using future costs.
                for i in order:
                    if spent+cost[i]>budget:
                        partial=max(0,budget-spent);spent=budget;break
                    chosen.add(int(i));spent+=cost[i]
                words=[w for i,s in enumerate(old) for w in (candidates[i]['action']['words'] if i in chosen else s['asr']['words'])]
                hyps=match_words(ref,words,base['diar_metrics']['mapping']);succ={s['id']:errors(s['text'],hyps[s['id']])['success'] for s in ref}
                c=cpwer(ref,words)
                allrows.append(dict(scene=a['scene'],meeting=scene['meeting'],ratio=ratio,policy=policy,seed=seed,
                    baseline_cost=basecost,budget=budget,spent=spent,partial_unfinished_cost=partial,scheduler_seconds=schedule,
                    completed_actions=len(chosen),success=sum(succ.values()),cpwer=c['cpwer'],
                    recovered=sum(succ[k] and not baseline_success[k] for k in succ),
                    harmed=sum(baseline_success[k] and not succ[k] for k in succ)))
    pd.DataFrame(allrows).to_csv(ROOT/'results/deployable_budget.csv',index=False)
    print(pd.DataFrame(allrows).groupby(['ratio','policy'])[['success','cpwer','recovered','harmed']].mean().to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['generate','evaluate']);a=p.parse_args();generate() if a.mode=='generate' else evaluate()
