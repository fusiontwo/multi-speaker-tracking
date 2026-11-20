"""Temporal N/K/O grid with measured responses and explicit synthetic activity."""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from scipy.cluster.hierarchy import linkage,cut_tree,fcluster
from scipy.spatial.distance import pdist
import torch
from .common import ROOT,SR,dump,progress,sha
from .identity_experiment import speech_anchor
from .models import AcousticModels
from .metrics import diarization

def activity_schedule(n,k,overlap,seed,duration=20):
    """2-second turns; one participant always has the base turn, all N occur."""
    rng=np.random.default_rng(seed);length=duration*SR
    mask=np.zeros((n,length),np.float32);segments=[]
    for block in range(duration//2):
        base=block%n;a=block*2*SR;b=(block+1)*2*SR
        mask[base,a:b]=1;segments.append(dict(speaker=str(base),start=a/SR,end=b/SR))
        if k>1:
            width=round((b-a)*overlap);left=a+((b-a)-width)//2;right=left+width
            others=rng.choice([i for i in range(n) if i!=base],k-1,replace=False)
            for other in others:
                mask[other,left:right]=1;segments.append(dict(speaker=str(other),start=left/SR,end=right/SR))
    return mask,segments

def associate(models,streams,n):
    t=time.perf_counter();vectors=[];windows=[]
    for channel,x in enumerate(streams):
        for span in models.vad(x):
            for start in np.arange(span['start'],span['end'],1.5):
                end=min(start+3,span['end'])
                if end-start<.2:continue
                vectors.append(models.embed(x[round(start*SR):round(end*SR)]))
                windows.append(dict(start=float(start),end=float(min(start+1.5,span['end'])),channel=channel))
    z=linkage(pdist(np.stack(vectors),metric='cosine'),method='average') if len(vectors)>1 else None
    output={}
    for name,count in [('unknown',None),('known',n)]:
        labels=(cut_tree(z,n_clusters=min(count,len(vectors))).ravel() if count else fcluster(z,.65,criterion='distance')) if z is not None else np.zeros(len(vectors),int)
        output[name]=[dict(w,speaker=f'spk_{int(label)}') for w,label in zip(windows,labels)]
    return output,time.perf_counter()-t

def smooth_mask(mask):
    out=mask.copy();fade=np.linspace(0,1,160,dtype=np.float32)
    for row in out:
        edges=np.diff(np.r_[0,row>0,0].astype(int));starts=np.where(edges==1)[0];ends=np.where(edges==-1)[0]
        for a,b in zip(starts,ends):
            f=min(160,(b-a)//2);row[a:a+f]*=fade[:f];row[b-f:b]*=fade[:f][::-1]
    return out

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);hw=Path(args.hardware)
    rows=json.loads((hw/'sequential_summary.json').read_text())['rows']
    accepted=[r for r in rows if r['accepted']]
    if len(accepted)<3:raise RuntimeError('At least three individually verified measured responses required')
    irpaths=[hw/f'device_{r["device_index"]:02d}_rir.npz' for r in accepted]
    irs=[np.mean(np.load(p)['responses'][:2],axis=0) for p in irpaths]
    noise,fs=sf.read(accepted[0]['raw'],dtype='float32',always_2d=True)
    noise=noise[:SR//2];noise-=noise.mean(0,keepdims=True)
    if fs!=SR or noise.shape[1]!=16 or np.mean(noise**2)<1e-16:raise RuntimeError('Valid measured 16-channel background required')
    bank=sorted(Path(args.clean_bank).glob('bank/*.npz'))
    if len(bank)<10:raise RuntimeError('Ten clean source identities required')
    dump(out/'protocol.json',dict(N=[4,8,10],K=[1,2,3],O=[0,.2,.4,.6],SIR=[-5,0,5],repeats=args.repeats,
        duration_seconds=20,expected_sessions=args.repeats*3*(1+2*3*3),
        tier='clean source + measured loudspeaker/room/microphone response + measured background, digital synthesis',
        invalid_combinations='K is peak active support; K=1 only O=0,SIR=null; K>1 only O>0',
        activity_reference='Exact imposed source-support intervals before convolution; natural within-turn pauses retained, NOT human-annotated phonetic activity. RIR tails are not extra turns.',
        SIR_measurement='reference channel 0, target identity 0 versus sum of all competing images, on target-supported overlap intervals',
        measured_noise='first 0.5 seconds of first accepted calibration capture, repeated identically; 20 dB global SNR at channel 0',
        pairing='same seeded ten speaker identities nested across N; five repeats; not an untouched test split',
        spatial_responses='validated response positions reused when N exceeds accepted physical positions; never evidence of ten simultaneous physical sources',
        conditions=['raw ECAPA known/unknown','P estimated MC-CSS -> ECAPA -> global AHC known/unknown'],
        unavailable='No calibrated azimuth/moving trajectory; no full-session ASR reference for the cropped sources',
        response_files=[dict(path=str(p),sha256=sha(p)) for p in irpaths]))
    from css.css import CssCfg,separate_and_stitch
    from css.helpers import load_css_model
    separator=load_css_model(ROOT/'models/css/css-models/notsofar/conformer1.0/mc')[0].eval()
    models=AcousticModels(asr=False,embedding=True);count=0
    for rep in range(args.repeats):
        rng=np.random.default_rng(20261116+rep);chosen=[bank[i] for i in rng.choice(len(bank),10,replace=False)]
        position_order=rng.permutation(len(irs));positions=[int(position_order[i%len(irs)]) for i in range(10)]
        sources=[]
        for path in chosen:
            q,_=speech_anchor(np.load(path)['query'])
            if len(q)<20*SR:raise RuntimeError('Insufficient disjoint query source for 20-second session')
            q=q[:20*SR].copy();q/=max(float(np.sqrt(np.mean(q*q))),1e-8);sources.append(q)
        for n in [4,8,10]:
            conditions=[(1,0.,None)]+list(itertools.product([2,3],[.2,.4,.6],[-5,0,5]))
            for k,overlap,sir in conditions:
                ident=f'r{rep}_N{n}_K{k}_O{overlap}_SIR{sir}';dest=out/ident;path=dest/'result.json'
                if path.exists():count+=1;continue
                mask,reference=activity_schedule(n,k,overlap,20261116+rep)
                tapered=smooth_mask(mask);images=[]
                for i in range(n):
                    h=irs[positions[i]];source=sources[i]*tapered[i]
                    images.append(np.stack([fftconvolve(source,h[:,m])[:len(source)] for m in range(16)],1).astype(np.float32))
                active=mask.sum(0);interval=(mask[0]>0)&(active>=2)
                target=images[0];inter=sum(images[1:]);gain=1.;measured_sir=None
                if sir is not None:
                    ep=np.sum(target[interval,0]**2);ip=np.sum(inter[interval,0]**2)
                    if min(ep,ip)<1e-12:raise RuntimeError('SIR interval lacks speech energy')
                    gain=float(np.sqrt(ep*10**(-sir/10)/ip));inter*=gain
                    measured_sir=float(10*np.log10(ep/np.sum(inter[interval,0]**2)))
                mix=target+inter;background=np.tile(noise,(int(np.ceil(len(mix)/len(noise))),1))[:len(mix)]
                ng=float(np.sqrt(np.mean(mix[:,0]**2)/(100*np.mean(background[:,0]**2))));mix+=ng*background
                mix*=.2/max(float(np.max(abs(mix))),1e-12)
                dump(dest/'case.json',dict(id=ident,repeat=rep,N=n,K=k,imposed_O=overlap,SIR=sir,measured_SIR=measured_sir,
                    measured_support_O_total=float(np.mean(active>=2)),measured_support_O_speech=float(np.sum(active>=2)/np.sum(active>0)),
                    source_files=[str(p) for p in chosen[:n]],response_indices=positions[:n],reference=reference,
                    competing_gain=gain,noise_gain=ng,annotation='imposed support, not speech-onset ground truth'))
                sf.write(dest/'mixture.wav',mix,SR,subtype='FLOAT')
                raw,cost=associate(models,[mix[:,0]],n)
                t=time.perf_counter();streams,_=separate_and_stitch(mix[None,:,:7],separator,SR,torch.device('cuda'),CssCfg(show_progressbar=False))
                torch.cuda.synchronize();css_seconds=time.perf_counter()-t
                p,pcost=associate(models,[np.asarray(s).ravel()[:len(mix)] for s in streams],n)
                scores={}
                for method,preds,seconds in [('raw',raw,cost),('P',p,pcost+css_seconds)]:
                    for knowledge,hyp in preds.items():
                        scores[method+'_'+knowledge]=dict(**diarization(reference,hyp,20),seconds=seconds,rtf=seconds/20)
                dump(dest/'hypotheses.json',dict(raw=raw,P=p))
                dump(path,dict(id=ident,repeat=rep,N=n,K=k,O=overlap,SIR=sir,metrics=scores));count+=1
                progress('NKO_session',id=ident,n_completed=count)
    dump(out/'completion.json',dict(sessions=count,status='completed'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hardware',required=True);p.add_argument('--clean-bank',required=True)
    p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=5);run(p.parse_args())
