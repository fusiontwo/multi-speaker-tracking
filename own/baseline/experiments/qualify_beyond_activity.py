"""Qualify the trained TA checkpoint and its activity operating point on native NOTSOFAR waveforms."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.losses import first_stop
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording
from evaluation.io import digest,load_audio,read_jsonl
from evaluation.metrics import diarization
from evaluation.intervals import by_speaker,intersect,duration
from scripts.serial_experiments import save

ROOT=Path('results/metrics/baseline_qualification/beyond_der')
WEIGHT=Path('checkpoints/beyond_der_local_baseline/averaged.pt')
MANIFEST=Path('results/manifests/sessions.jsonl')
GRID=[.15,.20,.25,.30,.35,.40,.425,.45,.475,.5,.525,.55,.60]


def tracks(active, length):
    out=[]
    for k in range(active.shape[1]):
        edge=np.diff(np.r_[False,active[:,k],False].astype('i1'))
        for a,b in zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1)):
            out.append(dict(speaker='spk'+str(k),start=float(a)*.01,end=min(float(b)*.01,length)))
    return sorted(out,key=lambda r:(r['start'],r['speaker']))


def occupancy(times,intervals):
    flag=np.zeros(len(times),dtype=bool)
    for a,b in intervals:flag[np.searchsorted(times,a):np.searchsorted(times,b)]=True
    return flag


def components(h,r):
    cross=h.astype('float64').T @ r.astype('float64')
    hi,ri=linear_sum_assignment(cross,maximize=True)
    nh=h.sum(1);nr=r.sum(1);correct=cross[hi,ri].sum()
    return np.array([np.maximum(nr-nh,0).sum(),np.maximum(nh-nr,0).sum(),np.minimum(nr,nh).sum()-correct,nr.sum()])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');args=ap.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.manual_seed(2026);torch.backends.mha.set_fastpath_enabled(False)
    model,frontend,ck=load_checkpoint(WEIGHT,args.device)
    sess={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar'}
    assert len(ck['averaging'])==10 and not set(ck['training_provenance']['train_groups'])&set(ck['training_provenance']['dev_groups'])
    archived={r['session']:r for r in read_jsonl('results/metrics/beyond_der_local/baseline/notsofar/predictions.jsonl')}
    proto=dict(weights=digest(WEIGHT),manifest=digest(MANIFEST),grid=GRID,existence=.5,seed=2026,
        selection='Minimum pooled 10 ms center-sampled Dev DER; tie nearest .5. Test uses fixed setting. Test results had previously been seen; exploratory local calibration.',
        dev=sorted(k for k,v in sess.items() if v['split']=='dev'),test=sorted(k for k,v in sess.items() if v['split']=='test'),code=digest(__file__))
    pp=ROOT/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=proto:raise ValueError('Changed qualification protocol')
    save(pp,proto)
    chosen=.5;rows=[];turn_scores=[];devscores=np.zeros((len(GRID),4))
    for split in ('dev','test'):
        for idx,sid in enumerate(proto[split]):
            s=sess[sid];rec=select_recording(s);folder=ROOT/split/sid;folder.mkdir(parents=True,exist_ok=True)
            file=folder/'posterior.npz'
            if not file.exists():
                wave,rate=load_audio(rec)
                if rate!=16000:raise ValueError('Native clock')
                feat=features(wave,rate,frontend);length=len(wave)/rate
                with torch.inference_mode():out=model(feat[None].to(args.device))
                probs=out['activity_logits'][0].sigmoid().cpu().numpy()
                count=first_stop(out['existence_logits'][0],.5)
                if abs(len(probs)*.01-length)>.0051:raise ValueError('Frame clock mismatch')
                np.savez_compressed(file,probs=probs,count=count,length=length,protocol=digest(pp))
            with np.load(file) as z:
                if str(z['protocol'])!=digest(pp):raise ValueError('Mixed prediction cache')
                probs=z['probs'];count=int(z['count']);length=float(z['length'])
            t=(np.arange(len(probs))+.5)*.01;valid=occupancy(t,s['uem'])
            refs=by_speaker(s['utterances'],s['uem'])
            ref=np.stack([occupancy(t,v) for v in refs.values()],axis=1)
            if split=='dev':
                for i,q in enumerate(GRID):devscores[i]+=components((probs[:,:count]>q)[valid],ref[valid])
                continue
            old=archived[sid];assert count==old['estimated_count'] and rec['recording']==old['recording']
            old_mask=np.stack([occupancy(t,by_speaker(old['segments']).get('spk'+str(i),[])) for i in range(count)],axis=1) if count else np.empty((len(t),0),bool)
            default=probs[:,:count]>.5
            delta=int(np.count_nonzero(old_mask!=default))
            # Include archived output as the authoritative default even if CPU produces boundary-level differences.
            row0=dict(session=sid,count=count,nref=len(refs),frame_decisions=default.size,differing_decisions=delta,
                      absolute_clock_error_s=abs(len(probs)*.01-length))
            for profile,q in [('original',.5),('dev_selected',chosen)]:
                pred=old['segments'] if profile=='original' else tracks(probs[:,:count]>q,length)
                scores=diarization(s['utterances'],pred,s['uem']);assigned=by_speaker(pred,s['uem'])
                mapping={r:h for h,r in scores['mapping'].items()};all_activity=by_speaker([dict(v,speaker='any') for v in pred],s['uem']).get('any',[])
                spans={key:np.asarray(value,dtype=float).reshape(-1,2) for key,value in assigned.items()}
                anysp=np.asarray(all_activity,dtype=float).reshape(-1,2)
                def covered(sp,a,b):
                    if sp is None or len(sp)==0:return 0.
                    lo=sp[:,1].searchsorted(a,side='right');hi=sp[:,0].searchsorted(b,side='left')
                    return float(np.maximum(0,np.minimum(sp[lo:hi,1],b)-np.maximum(sp[lo:hi,0],a)).sum())
                for u in s['utterances']:
                    iv=intersect([[u['start'],u['end']]],s['uem']);den=duration(iv)
                    if den<=0:continue
                    assigned_s=sum(covered(spans.get(mapping.get(u['speaker'])),a,b) for a,b in iv)
                    any_s=sum(covered(anysp,a,b) for a,b in iv)
                    turn_scores.append(dict(profile=profile,session=sid,utterance=u['utterance_id'],speaker=u['speaker'],
                        correct_s=assigned_s,any_s=any_s,duration=den,miss=assigned_s<.05*den,undetected=any_s<.05*den,
                        start=u['start'],end=u['end']))
                rows.append(dict(**row0,profile=profile,threshold=q,**{k:scores[k] for k in ('miss_seconds','false_alarm_seconds','confusion_seconds','reference_speaker_seconds','DER')}))
                if profile=='dev_selected': save(folder/'prediction.json',dict(threshold=q,segments=pred,mapping=scores['mapping']))
            if idx%20==0:print(split,idx,flush=True)
        if split=='dev':
            rates=devscores[:,:3].sum(1)/devscores[:,3]
            chosen=GRID[min(range(len(GRID)),key=lambda i:(rates[i],abs(GRID[i]-.5)))]
            freeze=dict(threshold=chosen,existence=.5,dev_recordings=len(proto['dev']),rates=dict(zip(map(str,GRID),rates)),protocol_sha=digest(pp))
            frozen=ROOT/'dev_threshold.json'
            if frozen.exists() and json.loads(frozen.read_text())!=freeze:raise ValueError('Dev result changed')
            save(frozen,freeze);print('dev locked',chosen,flush=True)
    r=pd.DataFrame(rows);r.to_csv(ROOT/'sessions.csv',index=False);ts=pd.DataFrame(turn_scores)
    ts.to_csv(ROOT/'turns.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    results={}
    for profile,g in r.groupby('profile'):
        rt=ts[ts.profile==profile];sec=g[['miss_seconds','false_alarm_seconds','confusion_seconds']].sum()
        results[profile]=dict(DER=sec.sum()/g.reference_speaker_seconds.sum(),components=(sec/g.reference_speaker_seconds.sum()).to_dict(),
            turns=len(rt),misses=int(rt.miss.sum()),missing_any=int(rt.undetected.sum()),meetings=len(g))
    g=r[r.profile=='original']
    save(ROOT/'summary.json',dict(results=results,selected=chosen,archive_frame_mismatches=int(g.differing_decisions.sum()),
        archive_decisions=int(g.frame_decisions.sum()),max_clock_error_s=float(g.absolute_clock_error_s.max()),
        init=ck['training_provenance']['initialization_sha256'],training_steps=ck['training_steps'] if 'training_steps' in ck else None,
        weight_sha256=digest(WEIGHT),dev_sha256=digest(ROOT/'dev_threshold.json'),turns_sha256=digest(ROOT/'turns.csv.gz')))
    print(results)


if __name__=='__main__':main()
