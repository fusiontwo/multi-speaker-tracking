"""Outcome-blind, paired 400-step validation of the official prior on two real local arrays."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter
import numpy as np
from scipy.signal import resample_poly, stft
from evaluation.io import digest, load_audio, read_jsonl
from scripts.serial_experiments import save

ROOT=Path('results/metrics/four_model_validation/arraydps')
MANIFEST=Path('results/manifests/sessions.jsonl')
ASR=Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
WEIGHT=Path('checkpoints/arraydps/model_ckpt.pt')
def words(s):
    return re.findall("[a-z0-9']+",re.sub('<[^>]+>',' ',s.lower()))

def common(s,rec,start,end,ref,overlap):
    return dict(dataset=s['dataset'],group=s['leakage_group'],session=s['session'],recording=rec['recording'],start=start,
        duration=round(end-start,6),ref=ref,overlap_ratio=overlap/(end-start))

def libri(s):
    rec=s['recordings'][0];groups=[];end=-1
    for u in sorted(s['utterances'],key=lambda x:x['start']):
        if u['start']>=end:groups.append([]);end=u['end']
        end=max(end,u['end']);groups[-1].append(u)
    for g in groups:
        if len(g)!=2 or g[0]['speaker']==g[1]['speaker']:continue
        a,b=g;lo=a['start'];hi=max(a['end'],b['end']);overlap=min(a['end'],b['end'])-b['start']
        if 2<=hi-lo<=8 and overlap>=.1 and all(len(words(u['text']))>=2 for u in g):
            yield common(s,rec,lo,hi,{u['speaker']:' '.join(words(u['text'])) for u in g},overlap)

def notsofar(s):
    from evaluation.intervals import by_speaker,intersect,duration
    r=next((r for r in s['recordings'] if r['recording']=='mc_plaza_0'),None)
    if not r:return
    for lo in range(0,int(s['uem'][0][1])-3,4):
        hi=lo+4
        if lo<s['uem'][0][0] or hi>min(s['uem'][0][1],r['duration']):continue
        u=[u for u in s['utterances'] if u['start']<hi and lo<u['end']]
        spans=list(by_speaker(u,[[lo,hi]]).values())
        if len(spans)!=2:continue
        ov=duration(intersect(*spans))
        if ov<.1:continue
        by=defaultdict(list)
        for turn in u:
            for token,a,b in turn.get('word_timing') or []:
                if lo<=(a+b)/2<hi:by[turn['speaker']].extend((a,w) for w in words(token))
        if len(by)==2 and min(map(len,by.values()))>=2:
            yield common(s,r,lo,hi,{k:' '.join(w for _,w in sorted(v,key=lambda x:x[0])) for k,v in by.items()},ov)

def rank(x):
    return sha256(f"20261123|{x['session']}|{x['start']}".encode()).hexdigest()

def register():
    ROOT.mkdir(exist_ok=True,parents=True)
    pp=ROOT/'protocol.json'
    if pp.exists():
        p=json.loads(pp.read_text())
        if p['code']!=digest(__file__) or p['manifest']!=digest(MANIFEST):raise ValueError('Registration changed')
        return p
    l=defaultdict(list);n=defaultdict(list)
    for s in read_jsonl(MANIFEST):
        if s['split']!='test':continue
        if s['dataset']=='libricss':l[s['leakage_group']].extend(libri(s))
        if s['dataset']=='notsofar':n[s['session']].extend(notsofar(s))
    cases=[]
    for group,pool in sorted(l.items()):
        low=sorted(pool,key=lambda c:c['overlap_ratio'])
        if len(low)<2:raise ValueError(f'Insufficient overlapping pairs {group}')
        half=len(low)//2;cases.extend([min(low[:half],key=rank),min(low[half:],key=rank)])
    nr=sorted((k for k,v in n.items() if v),key=lambda k:sha256(('20261123|'+k).encode()).hexdigest())[:18]
    for i,k in enumerate(nr):
        rr=sorted(n[k],key=lambda c:c['overlap_ratio']);m=len(rr)//2
        cases.append(min((rr[:m] if i%2==0 else rr[m:]) or rr,key=rank))
    assert len(l)==9 and len(cases)==36
    p=dict(code=digest(__file__),manifest=digest(MANIFEST),weights=digest(WEIGHT),asr=digest(ASR/'model.bin'),cases=cases,
        sampling='LibriCSS two whole, mutually overlapping isolated transcripts, split within parent at median overlap, one hash-selected each; NOTSOFAR eighteen hash-selected meetings, alternate within-meeting overlap half, four-second grid, word midpoint. Two distinct speakers and >=2 words each. Deliberately conditioned on known overlap, not continuous blind counting.',
        sources='known two or independently estimated Wax-Kailath MDL; median over 300-3000 Hz spectrum of 3 aligned mics. k=0 returns silence, k=1 returns mic0, k=2 uses identical seed/run as oracle. Three sensors permit at most two resolved sources in MDL.',
        sampler='one 400-step official executable trial, seed 2026, three microphones [0,1,2], reference image at mic0; no transcript selection; cpWER optimal permutation only in scoring.')
    save(pp,p);return p

def estimate(x):
    _,_,z=stft(x.T,fs=8000,nperseg=256,noverlap=128,boundary=None,padded=False)
    spec=z[:,10:97,:].transpose(1,0,2);n=spec.shape[-1];m=spec.shape[1]
    cov=spec@spec.conj().transpose(0,2,1)/n
    vals=np.linalg.eigvalsh(cov.astype('complex128'))[:,::-1].clip(1e-18)
    scores=[]
    for k in range(m):
        noise=vals[:,k:]
        scores.append(n*(m-k)*(np.log(noise.mean(1))-np.log(noise).mean(1))+.5*k*(2*m-k)*np.log(n))
    bins=np.argmin(scores,axis=0)
    return int(np.median(bins)),np.bincount(bins,minlength=m).tolist()

def main(stage):
    p=register()
    if stage=='register':return
    from faster_whisper import WhisperModel
    from meeteval.wer.wer.cp import cp_word_error_rate
    import soundfile as sf
    model=WhisperModel(str(ASR),device='cpu',cpu_threads=3,compute_type='int8',local_files_only=True)
    sessions={(s['dataset'],s['session']):s for s in read_jsonl(MANIFEST)}
    rows=[]
    for i,c in enumerate(p['cases']):
        dest=ROOT/f'case_{i:02d}';dest.mkdir(exist_ok=True)
        file=dest/'score.json'
        if file.exists():
            row=json.loads(file.read_text())
            if row['protocol']!=digest(ROOT/'protocol.json'):raise ValueError('Changed roster')
            rows.append(row);continue
        r=next(r for r in sessions[c['dataset'],c['session']]['recordings'] if r['recording']==c['recording'])
        x,sr=load_audio(r,c['start'],c['start']+c['duration'],[0,1,2]);assert sr==16000
        x8=resample_poly(x,1,2,axis=0)
        t=perf_counter();k,bins=estimate(x8);count_s=perf_counter()-t
        sampler=dest/'separator';receipt=sampler/'run.json'
        cmd=['.venv-gpu/bin/python','-m','baselines.arraydps.run','--dataset',c['dataset'],'--session',c['session'],'--recording',c['recording'],'--start',str(c['start']),'--duration',str(c['duration']),'--channels','0','1','2','--speakers','2','--speaker-count-source','oracle','--deterministic-backend','--output',str(sampler)]
        if not receipt.exists():
            save(dest/'command.json',cmd)
            with (dest/'sampler.log').open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        run=json.loads(receipt.read_text())
        assert run['checkpoint_sha256']==p['weights'] and run['steps']==400 and run['channels']==[0,1,2] and run['num_sources']==2
        streams=[sf.read(sampler/f'trial0_reference_s{j}.wav',dtype='float32') for j in range(2)]
        assert all(rate==8000 and len(stream)==len(x8) and np.isfinite(stream).all() for stream,rate in streams)
        scores={}
        for method,ys in [('raw',[x8[:,0]]),('oracle',[stream for stream,_ in streams])]:
            start=perf_counter();hyp={}
            for j,y in enumerate(ys):
                segments,_=model.transcribe(resample_poly(y,2,1),language='en',task='transcribe',beam_size=5,temperature=0.,
                    condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
                hyp[str(j)]=' '.join(w for seg in segments for w in words(seg.text))
            scores[method]=dict(score=asdict(cp_word_error_rate(c['ref'],hyp)),hyp=hyp,asr_seconds=perf_counter()-start)
        scores['estimated']=scores['oracle'] if k==2 else scores['raw'] if k==1 else dict(score=asdict(cp_word_error_rate(c['ref'],{})),hyp={},asr_seconds=0.)
        row=dict(protocol=digest(ROOT/'protocol.json'),case=i,**c,count=k,bin_counts=bins,count_seconds=count_s,scores=scores,
            sampler=run['measurements'][0],preprocessing=run['preprocessing_seconds'],load=run['model_load_seconds'],receipt=digest(receipt))
        save(file,row);rows.append(row);print('completed',i,c['dataset'],k,flush=True)
    summary={}
    for ds in ('libricss','notsofar'):
        group=[r for r in rows if r['dataset']==ds];stats={}
        for action in ('raw','oracle','estimated'):
            sums={key:sum(r['scores'][action]['score'][key] for r in group) for key in ('errors','length','insertions','deletions','substitutions')}
            durations=sum(r['duration'] for r in group);used=[r for r in group if action=='oracle' or action=='estimated' and r['count']==2]
            sec=sum(r['sampler']['sampling_and_postfilter_seconds']+r['preprocessing'] for r in used)
            asr=sum(r['scores'][action]['asr_seconds'] for r in group)
            count=sum(r['count_seconds'] for r in group) if action=='estimated' else 0.
            stats[action]=dict(**sums,cpWER=sums['errors']/sums['length'],separation_RTF=sec/durations,ASR_seconds=asr,
                count_seconds=count,warm_processing_RTF=(sec+asr+count)/durations,peak_sampler_GPU_bytes=max([r['sampler']['peak_gpu_memory_bytes'] for r in used] or [0]),
                sampler_seconds=sec,sampler_model_load_seconds=sum(r['load'] for r in used),sampler_calls=len(used))
        summary[ds]=dict(crops=len(group),groups=len({r['group'] for r in group}),duration=sum(r['duration'] for r in group),
                        estimated_count_histogram=np.bincount([r['count'] for r in group],minlength=3).tolist(),policies=stats)
    save(ROOT/'summary.json',summary)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['register','run']);main(ap.parse_args().stage)
