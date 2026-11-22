"""Development-only, GT-enrolled speaker prototype diagnostic, NOT a paper baseline.
First half of each development session supplies solo enrollment utterances;
second half is probed. Every channel shares sample indices and preprocessing.
Unenrolled speakers are explicitly counted as errors, not silently excluded.
"""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import argparse,json,time
import numpy as np
from evaluation.io import read_jsonl,write_jsonl,load_audio,digest
from evaluation.spatial import spectrum,scm
from evaluation.intervals import by_speaker,activity_segments,intersect,duration

def norm(v):return v/(np.linalg.norm(v)+1e-12)

def descriptors(z,channels,ref):
    z=z[list(channels)];r=channels.index(ref);mag=np.abs(z)
    # 16 broad frequency groups, fixed before this run. These are diagnostic choices, not model settings.
    groups=np.array_split(np.arange(1,z.shape[1]),16)
    logmag=np.log(mag[r].mean(-1)+1e-8)
    mono=np.array([logmag[g].mean() for g in groups]);mono-=mono.mean()
    out={'magnitude':norm(mono)}
    if len(channels)==1:return out
    other=[c for c in range(len(channels)) if c!=r]
    phase=z[other]*z[r].conj();unit=phase/(np.abs(phase)+1e-10)
    # Circular time mean; never average wrapped angles.
    ph=np.concatenate([np.concatenate([unit[:,g].real.mean((1,2)),unit[:,g].imag.mean((1,2))]) for g in groups])
    out['IPD']=norm(ph)
    level=20*np.log10((mag[other]+1e-8)/(mag[r]+1e-8))
    out['ILD']=norm(np.concatenate([level[:,g].mean((1,2)) for g in groups]))
    R=scm(z);d=np.diagonal(R,axis1=1,axis2=2).real
    coherence=R/np.sqrt(d[:,:,None]*d[:,None,:]+1e-12)
    tri=np.triu_indices(len(channels),1)
    upper=np.stack([coherence[g].mean(0)[tri] for g in groups])
    out['SCM']=norm(np.r_[upper.real.ravel(),upper.imag.ravel()])
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/spatial_probe.json');a=p.parse_args();cfg=json.loads(Path(a.config).read_text())
    sessions=read_jsonl('results/manifests/sessions.jsonl');allrows=[];costs=[]
    for dataset in cfg['datasets']:
        ss=[s for s in sessions if s['dataset']==dataset and s['split']=='dev' and s['utterances'] and any(r['channels']>1 for r in s['recordings'])][:cfg['max_sessions_per_dataset']]
        for s in ss:
            rec=next(r for r in s['recordings'] if r['channels']>1);C=rec['channels'];ref=0
            subsets=[(0,)]+[tuple(x) for n in [2,4] if n<=C for x in combinations(range(C),n) if 0 in x]+[tuple(range(C))]
            subsets=list(dict.fromkeys(subsets));half=rec['duration']/2
            active=activity_segments(by_speaker(s['utterances']));prototypes=defaultdict(list);probes=[];t0=time.perf_counter();read_secs=0.;feature_secs=0.
            for u in sorted(s['utterances'],key=lambda u:u['start']):
                if u.get('annotation_kind')=='nonlexical' or u['end']-u['start']<cfg['min_utterance_seconds']:continue
                start=u['start'];end=min(u['end'],start+cfg['max_audio_seconds'])
                if end>rec['duration']:continue
                iv=[[start,end]];ov=sum(duration(intersect(iv,[[a,b]])) for a,b,sp in active if len(sp)>1)/(end-start)
                role='enroll' if u['end']<=half and ov<=1e-9 else ('probe' if u['start']>=half else 'exclude')
                if role=='exclude':continue
                t=time.perf_counter();audio,sr=load_audio(rec,start,end);read_secs+=time.perf_counter()-t
                t=time.perf_counter();z=spectrum(audio,sr,cfg['n_fft'],cfg['hop'])
                desc={}
                for channels in subsets:
                    for feature,v in descriptors(z,channels,ref).items():desc[(channels,feature)]=v
                feature_secs+=time.perf_counter()-t
                if role=='enroll':
                    for key,v in desc.items():prototypes[(key,u['speaker'])].append(v)
                else:probes.append((u,ov,desc))
            means={k:norm(np.mean(v,0)) for k,v in prototypes.items()}
            for u,ov,desc in probes:
                for key,v in desc.items():
                    candidates={speaker:float(v@mean) for (other,speaker),mean in means.items() if other==key}
                    best=max(candidates,key=candidates.get) if candidates else None
                    allrows.append(dict(dataset=dataset,session=s['session'],leakage_group=s['leakage_group'],recording=rec['recording'],split='dev',
                        utterance_id=u['utterance_id'],speaker=u['speaker'],start=u['start'],duration=u['duration'],
                        overlap_ratio=ov,channel_subset=list(key[0]),channels=len(key[0]),reference_channel=ref,
                        feature=key[1],predicted_speaker=best,correct=best==u['speaker'],enrolled=u['speaker'] in candidates,
                        score=candidates.get(best),oracle_enrollment=True,protocol_sha256=digest(a.config)))
            costs.append(dict(dataset=dataset,session=s['session'],recording=rec['recording'],elapsed_seconds=time.perf_counter()-t0,
                read_seconds=read_secs,feature_seconds=feature_secs,probe_utterances=len(probes),enrollment_utterances=sum(len(v) for k,v in prototypes.items() if k[0]==((0,),'magnitude'))))
            print(dataset,s['session'],'probes',len(probes),'elapsed',costs[-1]['elapsed_seconds'],flush=True)
    write_jsonl('results/metrics/spatial_probe.jsonl',allrows);write_jsonl('results/metrics/spatial_probe_costs.jsonl',costs)
    print('Rows',len(allrows),flush=True)
if __name__=='__main__':main()
