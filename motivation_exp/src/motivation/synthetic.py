"""Controlled Level A screen; neither natural ten-person meeting nor measured room."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from .common import ROOT,dump,provenance
from .icsi import read_meeting,decode
from .metrics import sisdr,errors

SR=16000
def sources():
    path=ROOT/'data/sources/manifest.json'
    if path.exists():return json.loads(path.read_text())
    rows=[];seen=set()
    for mid in ['Buw001','Bmr024','Bed004','Bmr001']:
        m=read_meeting(mid)
        for s in m['segments']:
            if s['speaker'] in seen or not s['channel'] or s['uncertain']:continue
            if not 1.5<s['end']-s['start']<4.5 or len(s['text'].split())<5:continue
            # Require an isolated turn according to annotations, not separated clean speech.
            if any(z['speaker']!=s['speaker'] and z['start']<s['end']+.1 and z['end']>s['start']-.1 for z in m['segments']):continue
            x=decode(mid,s['channel'],max(0,s['start']-.1),s['end']+.1)
            rms=np.sqrt(np.mean(x*x))
            if rms<.001 or np.max(np.abs(x))>=.99:continue
            p=ROOT/'data/sources'/f'{s["speaker"]}.wav';p.parent.mkdir(parents=True,exist_ok=True)
            x=x/(rms+1e-9)*.035
            if np.max(np.abs(x))>.5:x*=.5/np.max(np.abs(x))
            sf.write(p,x,SR,subtype='FLOAT');row=dict(**s,path=str(p),meeting=mid,
                waveform_origin='isolated headset segment; residual noise/leakage possible',duration=len(x)/SR)
            rows.append(row);seen.add(s['speaker'])
            if len(rows)==10:dump(path,rows);return rows
    raise RuntimeError('Could not select 10 distinct sources')

def microphones():
    return np.array([[a*.042-.063,b*.042-.063,0.] for a in range(4) for b in range(4)])

def delay(x,seconds,n):
    # Fractional interpolation; one common waveform clock, not independent ADCs.
    t=np.arange(n)-seconds*SR
    return np.interp(t,np.arange(len(x)),x,left=0,right=0).astype(np.float32)

def generate(count,seed,overlap,reverb=False):
    rng=np.random.default_rng(seed);src=sources();mic=microphones()
    indices=np.arange(count);rng.shuffle(indices)
    angles=np.arange(count)*2*np.pi/count+.17*seed
    positions=np.column_stack([1.5*np.cos(angles),1.5*np.sin(angles),np.full(count,.15)])
    starts=[];end=1.
    for i in range(count):
        starts.append(max(1,end-overlap*(src[i]['duration'] if i else 0)))
        end=starts[-1]+src[i]['duration']+.15
    n=int((end+1)*SR);images=[];utts=[]
    for i in range(count):
        dry,_=sf.read(src[i]['path'],dtype='float32');pos=positions[indices[i]]
        image=np.zeros((n,16),np.float32)
        d=np.linalg.norm(mic-pos,axis=1)
        for ch in range(16):
            image[:,ch]=delay(dry,starts[i]+d[ch]/343,n)/d[ch]
            if reverb:
                for axis,wall in [(0,3.),(1,2.5),(2,2.)]:
                    reflected=pos.copy();reflected[axis]=2*wall-pos[axis]
                    dr=np.linalg.norm(mic[ch]-reflected)
                    image[:,ch]+=.55*delay(dry,starts[i]+dr/343,n)/dr
        images.append(image);utts.append(dict(id=f'A_{seed}_{count}_{overlap}_{i}',speaker=src[i]['speaker'],
            text=src[i]['text'],start=starts[i]+d[0]/343,end=starts[i]+d[0]/343+len(dry)/SR,position=pos.tolist(),source=src[i]['path']))
    images=np.stack(images);noise=rng.normal(0,.0003,(n,16)).astype(np.float32)
    mix=images.sum(0)+noise
    return mix,images,utts

def ds(mix,pos,channels):
    d=np.linalg.norm(microphones()[channels]-np.asarray(pos),axis=1)
    # Align all channels to microphone zero's propagation time.
    d0=np.linalg.norm(microphones()[0]-np.asarray(pos))
    y=sum(delay(mix[:,ch],-(dd-d0)/343,len(mix))*dd/d0 for ch,dd in zip(channels,d))/len(channels)
    return y

def run(asr=False):
    from .models import Models
    model=Models(diarize=False) if asr else None
    rows=[];scenes=[]
    for seed in [11,29]:
      for count in [2,4,6,8,10]:
       for ov in [0.,.65]:
        mix,images,utts=generate(count,seed,ov,reverb=seed==29)
        sid=f'A_s{seed}_n{count}_o{ov}';duration=len(mix)/SR
        activity=np.zeros(int(np.ceil(duration*100)),int)
        for u in utts:activity[int(u['start']*100):int(u['end']*100)]+=1
        scenes.append(dict(id=sid,seed=seed,speaker_count=count,overlap_parameter=ov,reflections=seed==29,
            measured_overlap_ratio=float((activity>1).sum()/max((activity>0).sum(),1)),maximum_concurrent_sources=int(activity.max()),
            level='A',natural_conversation=False,context_continuity='not preserved; isolated ICSI turns combined',
            positions=[u['position'] for u in utts],playback_mapping=None,utterances=utts,duration=duration))
        for i,u in enumerate(utts):
            a=int(u['start']*SR);b=int(u['end']*SR);ref=images[i,a:b,0]
            rng=np.random.default_rng(seed+i)
            for k in [1,2,4,8,12,16]:
                for method in ['fixed','random','energy','oracle_snr']:
                    t=time.perf_counter()
                    if method=='fixed':chs=np.linspace(0,15,k,dtype=int)
                    elif method=='random':chs=np.sort(rng.choice(16,k,replace=False))
                    elif method=='energy':chs=np.argsort(np.mean(mix[a:b]**2,axis=0))[-k:]
                    else:
                        q=np.mean(images[i,a:b]**2,axis=0)/(np.mean((mix[a:b]-images[i,a:b])**2,axis=0)+1e-12)
                        chs=np.argsort(q)[-k:]
                    selection=time.perf_counter()-t;t=time.perf_counter()
                    y=ds(mix,u['position'],chs);processing=time.perf_counter()-t
                    row=dict(scene=sid,speaker=u['speaker'],count=count,seed=seed,overlap_parameter=ov,
                        k=k,method=method,channels=chs.tolist(),sisdr=sisdr(ref,y[a:b]),
                        selection_seconds=selection,processing_seconds=processing,rtf=(selection+processing)/duration,
                        oracle='target geometry'+(' + target source images' if method=='oracle_snr' else ''),
                        asr_seconds=None,wer=None,success=None)
                    # Prespecified inexpensive ASR slice; all other rows remain null, never fabricated.
                    if model and count in [2,10] and i<2 and method=='fixed':
                        r=model.transcribe(y[max(0,a-1600):min(len(y),b+1600)])
                        row.update(asr_seconds=r['seconds'],**errors(u['text'],r['text']),hypothesis=r['text'])
                    rows.append(row)
            # Digital gain must not change SI-SDR absent clipping: negative control.
            rows.append(dict(scene=sid,speaker=u['speaker'],count=count,seed=seed,overlap_parameter=ov,k=1,method='digital_gain_2x',
                sisdr=sisdr(ref,2*mix[a:b,0]),sisdr_raw=sisdr(ref,mix[a:b,0]),oracle='none',wer=None,asr_seconds=None,success=None))
        print('synthetic',sid,flush=True)
        pd.DataFrame(rows).to_csv(ROOT/'results/synthetic.csv',index=False)
        dump(ROOT/'data/synthetic_scenes.json',scenes)
    dump(ROOT/'results/synthetic_provenance.json',provenance({'asr':asr,'seeds':[11,29],
        'warning':'Seed 29 and reflections are confounded; do not infer room effect. Geometry known; this is not deployable steering.'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--asr',action='store_true');a=p.parse_args();run(a.asr)
