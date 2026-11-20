"""WOLF head-microphone exploratory identity study with explicit leakage limits."""
import argparse
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .common import ROOT,SR,dump,append,progress,fingerprint
from .models import AcousticModels
from .metrics import verification

def speech_anchor(query):
    """Center the shortest (0.5 s) crop on the strongest 20-ms frame in the first 2 s."""
    frame=320;cs=np.concatenate([[0.],np.cumsum(query.astype(np.float64)**2)])
    starts=np.arange(4000,min(32000,len(query)-8*SR),160)
    if not len(starts):return query,0
    energy=cs[starts+frame]-cs[starts]
    start=int(starts[int(np.argmax(energy))]+frame//2-4000)
    return query[start:],start

def prepare_clean(out,source_root=None):
    root=Path(source_root) if source_root else ROOT/'data/LibriSpeech/dev-clean';bank=[]
    for speaker in sorted(p for p in root.iterdir() if p.is_dir()):
        files=sorted(speaker.glob('*/*.flac'));cut=len(files)//2;halves=[];used=[]
        for group in [files[:cut],files[cut:]]:
            chunks=[];paths=[]
            for path in group:
                x,sr=sf.read(path,dtype='float32')
                if sr!=SR:raise ValueError('LibriSpeech rate mismatch')
                chunks.append(x);paths.append(str(path))
                if sum(map(len,chunks))>=24*SR:break
            halves.append(np.concatenate(chunks)[:24*SR]);used.append(paths)
        if min(map(len,halves))<10*SR:continue
        dest=out/'bank'/f'{speaker.name}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,enrollment=halves[0],query=halves[1])
        info=dict(session='librispeech_'+root.name.replace('-','_'),speaker=speaker.name,path=str(dest),source_files=used,
                  purity='LibriSpeech clean subset',split='disjoint enrollment/query utterance files')
        dump(dest.with_suffix('.json'),info);bank.append(info)
    return bank

def prepare_wolf(models,out):
    root=ROOT.parents[1]/'wolf-dataset';bank=[];audit=[]
    for folder in sorted(root.glob('wolf_*/audio')):
        for path in sorted(folder.glob('*_[A-Z].wav')):
            dest=out/'bank'/f'{path.stem}.npz';meta=dest.with_suffix('.json')
            if dest.exists() and meta.exists():
                bank.append(dict(json.loads(meta.read_text()),path=str(dest)));continue
            x,sr=sf.read(path,dtype='float32',always_2d=True)
            if x.shape[1]!=1:raise ValueError(f'Head microphone not mono: {path}')
            x=x[:,0]
            if sr!=SR:
                from math import gcd
                g=gcd(sr,SR);x=resample_poly(x,SR//g,sr//g).astype(np.float32)
            vad=models.vad(x)
            # Choose disjoint VAD regions by a fixed chronological rule; no embedding-quality selection.
            segments=[v for v in vad if v['end']-v['start']>=2.]
            boundary=len(x)//2
            halves=[];used=[]
            for lo,hi in [(0,boundary),(boundary,len(x))]:
                chunks=[];times=[]
                for s in segments:
                    a=max(lo,round(s['start']*SR));b=min(hi,round(s['end']*SR))
                    if b-a<SR:continue
                    chunks.append(x[a:b]);times.append([a/SR,b/SR])
                    if sum(map(len,chunks))>=24*SR:break
                halves.append(np.concatenate(chunks)[:24*SR] if chunks else np.array([],np.float32));used.append(times)
            info=dict(session=folder.parent.name,speaker=path.stem,original=str(path),
                      sample_rate_original=sr,original_seconds=len(x)/SR,
                      source_intervals=used,available_seconds=[len(h)/SR for h in halves],
                      purity='unverified_headmic_with_possible_crosstalk',global_identity='not available')
            audit.append(info)
            if min(map(len,halves))<10*SR:
                progress('wolf_bank',speaker=path.stem,event='insufficient_disjoint_speech');continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest,enrollment=halves[0],query=halves[1])
            dump(meta,info);bank.append(dict(info,path=str(dest)))
        progress('wolf_bank',session=folder.parent.name,n_speakers=len(bank))
    dump(out/'bank_audit.json',dict(rows=audit,n_retained=len(bank),
         caveat='VAD does not prove target identity or clean isolation; this cannot replace clean-source A1.'))
    return bank

def run(args):
    out=Path(args.output);fid=fingerprint(vars(args));models=AcousticModels(asr=False,embedding=True)
    bank=prepare_wolf(models,out) if args.source=='wolf' else prepare_clean(out,getattr(args,'source_root',None));groups=defaultdict(list)
    for item in bank:groups[item['session']].append(item)
    eligible=[s for s in sorted(groups) if len(groups[s])>=10]
    if not eligible:raise RuntimeError('No source group has ten usable speaker tracks')
    dump(out/'protocol.json',dict(fingerprint=fid,model='ECAPA-TDNN',
         source=args.source,source_root=getattr(args,'source_root',None),status='exploratory WOLF headmic screen' if args.source=='wolf' else 'controlled clean-source digital-mixture A1',
         N=[2,4,6,8,10],K=[1,2,3],duration=[.5,1,2,4,8],SIR=[-10,-5,0,5,10],
         overlap=[0,.2,.4,.6,.8],pairing_repeats=args.repeats,
         enrollment_seconds=10,split='nonoverlapping recording halves, session-local labels' if args.source=='wolf' else 'disjoint utterance files within speaker; specified LibriSpeech source root',
         invalid_combinations='K=1: O=0/SIR=null; K>1: O>0 and N>=K',
         overlap_definition='imposed interference-support fraction, not measured speech O_total/O_speech',
         sir_definition='target/total competing energy on imposed overlap interval',
         query_crop='0.5-second crop centered on strongest 20-ms frame in first 2 s; nested longer crops share the start; offsets retained',
         unknown_detection='held-out headmic identity, max cosine score; no tuned threshold',
         reuse='Identical mixture embeddings reused across candidate-inventory N within a pairing; enrollment embeddings reused by source path. Accuracy trials remain paired. Incremental runtime and original embedding runtime are separate.',
         caveats=(['Headmic crosstalk has not been human-verified.',
                  'N is candidate enrollment inventory size; this is not an N-speaker temporal session.',
                  'Cannot claim global speaker-disjoint split without WOLF identity mapping.'] if args.source=='wolf' else
                  ['No room simulation in this acoustic identity experiment.','N is enrollment inventory size; K controls interfering sources.'])))
    records=[];done=set();p=out/'trials.jsonl'
    if p.exists():
        records=[json.loads(l) for l in p.read_text().splitlines()];done={r['trial_id'] for r in records}
        if any(r['fingerprint']!=fid for r in records):raise RuntimeError('Stale identity output')
    enrollment_cache={}
    for rep in range(args.repeats):
        session=eligible[rep%len(eligible)];items=groups[session]
        rng=np.random.default_rng(20261116+rep);order=rng.permutation(len(items));items=[items[i] for i in order]
        audio=[];offsets=[]
        for item in items:
            a=np.load(item['path']);query,offset=speech_anchor(a['query'])
            audio.append(dict(enrollment=a['enrollment'],query=query));offsets.append(offset)
        for item,a in zip(items,audio):
            if item['path'] not in enrollment_cache:enrollment_cache[item['path']]=models.embed(a['enrollment'][:10*SR])
        enroll=np.stack([enrollment_cache[item['path']] for item in items])
        stratum=None;bounds=None
        if args.source=='clean':
            pairs=sorted((float(enroll[i]@enroll[j]),i,j) for i in range(len(items)) for j in range(i+1,len(items)))
            stratum=rep%5;pool=pairs[len(pairs)*stratum//5:len(pairs)*(stratum+1)//5]
            bounds=[pool[0][0],pool[-1][0]]
            seen_pairs={frozenset([r['target'],*r['competing']]) for r in records if r['repeat']<rep and r['K']==2 and r['similarity_stratum']==stratum}
            pool=[pair for pair in pool if frozenset([items[pair[1]]['speaker'],items[pair[2]]['speaker']]) not in seen_pairs]
            if not pool:raise RuntimeError('No unused source pairing in similarity stratum')
            _,first,second=pool[int(rng.integers(len(pool)))]
            order=[first,second]+[i for i in range(len(items)) if i not in (first,second)]
            items=[items[i] for i in order];audio=[audio[i] for i in order];offsets=[offsets[i] for i in order];enroll=enroll[order]
        clean_cache={};mixture_cache={}
        for n,dur in itertools.product([2,4,6,8,10],[.5,1,2,4,8]):
            samples=round(dur*SR);target=audio[0]['query'][:samples].copy()
            target/=max(float(np.sqrt(np.mean(target**2))),1e-8)
            if dur not in clean_cache:clean_cache[dur]=models.embed(target)
            clean_e=clean_cache[dur]
            conditions=[(1,0.,None)]+list(itertools.product([k for k in [2,3] if k<=n],[.2,.4,.6,.8],[-10,-5,0,5,10]))
            for k,overlap,sir in conditions:
                tid=f'{rep}:{n}:{dur}:{k}:{overlap}:{sir}'
                if tid in done:continue
                x=target.copy();active=round(samples*overlap)
                if k>1:
                    inter=sum(a['query'][:samples]/max(float(np.sqrt(np.mean(a['query'][:samples]**2))),1e-8) for a in audio[1:k])
                    lo=(samples-active)//2;hi=lo+active
                    mask=np.zeros(samples,np.float32);mask[lo:hi]=1
                    inter*=mask
                    target_energy=float(np.sum(target[lo:hi]**2));inter_energy=float(np.sum(inter**2))
                    if min(target_energy,inter_energy)<1e-12:
                        append(out/'invalid_trials.jsonl',dict(trial_id=tid,reason='Zero energy in the defined SIR measurement interval',
                            target_energy=target_energy,interference_energy=inter_energy,repeat=rep,N=n,K=k,duration=dur,imposed_overlap=overlap,SIR=sir))
                        continue
                    desired=target_energy*10**(-sir/10)
                    inter*=np.sqrt(desired/max(float(np.sum(inter**2)),1e-12));x+=inter
                    measured=10*np.log10(float(np.sum(target[lo:hi]**2))/max(float(np.sum(inter[lo:hi]**2)),1e-12))
                else:measured=None
                t=time.perf_counter();cache_key=(dur,k,overlap,sir);reused=cache_key in mixture_cache
                if not reused:
                    e=models.embed(x);mixture_cache[cache_key]=(e,time.perf_counter()-t)
                e,embedding_seconds=mixture_cache[cache_key];score=enroll[:n]@e
                row=dict(trial_id=tid,fingerprint=fid,session=session,repeat=rep,N=n,K=k,duration=dur,
                         SIR=sir,measured_sir=measured,imposed_overlap=overlap,target=items[0]['speaker'],
                         competing=[i['speaker'] for i in items[1:k]],genuine_score=float(score[0]),
                         query_offsets_samples=offsets[:k],
                         similarity_stratum=stratum,similarity_stratum_bounds=bounds,
                         impostor_scores=score[1:].tolist(),margin=float(score[0]-max(score[1:])),
                         target_rank=int(np.sum(score>score[0])+1),embedding_drift=float(1-e@clean_e),
                         clean_pair_similarity=float(enroll[0]@enroll[1]),seconds=time.perf_counter()-t,
                         embedding_reused_across_N=reused,original_embedding_seconds=embedding_seconds)
                append(p,row);records.append(row)
            # Absent identity is never in the enrollment candidate set.
            if len(audio)>n:
                e=models.embed(audio[n]['query'][:samples])
                dump(out/'unknown'/f'{rep}_{n}_{dur}.json',dict(session=session,N=n,duration=dur,
                    unknown_speaker=items[n]['speaker'],max_cosine=float(max(enroll[:n]@e)),threshold=None))
        progress('wolf_identity',repeat=rep,event='done',n_trials=len(records))
    summaries=[]
    keys=['N','K','duration','SIR','imposed_overlap','similarity_stratum'];buckets=defaultdict(list)
    for r in records:buckets[tuple(r[k] for k in keys)].append(r)
    for key,rr in buckets.items():
        scores=[];labels=[]
        for r in rr:scores.extend([r['genuine_score']]+r['impostor_scores']);labels.extend([1]+[0]*len(r['impostor_scores']))
        summaries.append(dict(zip(keys,key),n_trials=len(rr),**verification(scores,labels),
            mean_margin=float(np.mean([r['margin'] for r in rr])),top1_accuracy=float(np.mean([r['target_rank']==1 for r in rr]))))
    unknown=[]
    for n,duration in itertools.product([2,4,6,8,10],[.5,1,2,4,8]):
        negatives=[json.loads(p.read_text())['max_cosine'] for p in (out/'unknown').glob(f'*_{n}_{duration}.json')]
        positives=[max([r['genuine_score']]+r['impostor_scores']) for r in records if r['N']==n and r['duration']==duration and r['K']==1]
        unknown.append(dict(N=n,duration=duration,n_known=len(positives),n_unknown=len(negatives),
                            **verification(positives+negatives,[1]*len(positives)+[0]*len(negatives))))
    dump(out/'summary.json',dict(fingerprint=fid,conditions=summaries,n_trials=len(records),unknown_detection=unknown,
         complete_scope=f'ECAPA {args.source} grid only; TSE is a separate experiment'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--source',choices=['wolf','clean'],default='wolf')
    p.add_argument('--source-root')
    run(p.parse_args())
