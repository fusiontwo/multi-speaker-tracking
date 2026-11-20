"""Validated sequential ten-device speech replay; NOT simultaneous conversation."""
import argparse
import concurrent.futures
import importlib.util
import json
import subprocess
import time
import numpy as np
import soundfile as sf
from scipy import signal
from .hardware import record
from .common import ROOT,PARENT,dump,provenance
from .synthetic import sources
from .metrics import errors
from .models import Models

def replay(rotation):
    spec=importlib.util.spec_from_file_location('existing_playback',PARENT/'play_10_speakers.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);sinks=mod.discover_speakers('UACDemo')
    src=sources();out=ROOT/'results/hardware'/f'speech_stimuli_{rotation}';out.mkdir(exist_ok=True)
    t=np.arange(24000)/48000;probe=(.06*signal.chirp(t,500,.5,5500)*signal.windows.tukey(len(t),.3)).astype(np.float32)
    files=[];duration=0
    for i,s in enumerate(src):
        x,sr=sf.read(s['path'],dtype='float32');x=signal.resample_poly(x,3,1)
        stim=np.zeros(len(x)+int(3.2*48000),np.float32)
        stim[:len(probe)]=probe # Wake-up marker, excluded from alignment fit.
        stim[int(.8*48000):int(.8*48000)+len(probe)]=probe
        stim[int(1.6*48000):int(1.6*48000)+len(x)]=x
        marker=1.6+len(x)/48000+.3
        stim[int(marker*48000):int(marker*48000)+len(probe)]=probe
        p=out/f'source_{i}.wav';sf.write(p,np.column_stack([stim,stim]),48000,subtype='PCM_16')
        files.append((p,marker));duration+=len(stim)/48000+.05
    timings=[];pool=concurrent.futures.ThreadPoolExecutor(1);jobs=[]
    def play():
        t0=time.perf_counter()
        for i,(p,marker) in enumerate(files):
            dev=(i+rotation)%10;start=time.perf_counter()-t0
            r=subprocess.run(['aplay','-D',f'hw:{sinks[dev]["properties"]["alsa.card"]},0',str(p)],capture_output=True,text=True,timeout=15)
            timings.append(dict(source=i,device=dev,start=start,marker2=marker,returncode=r.returncode,stderr=r.stderr))
    def begin():jobs.append(pool.submit(play))
    try:raw=record(f'speech_rotation{rotation}',int(np.ceil(duration))+4,begin);jobs[0].result()
    finally:pool.shutdown()
    dump(ROOT/f'results/audit/physical_timing_rotation{rotation}.json',dict(raw=str(raw),timings=timings,sources=src))
    x,fs=sf.read(raw,always_2d=True);template=signal.resample_poly(probe,1,3);rows=[]
    for tm in timings:
        peaks=[]
        for tt in [.8,tm['marker2']]:
            lo=int((tm['start']+tt-.1)*fs);hi=min(len(x),int((tm['start']+tt+.8)*fs)+len(template));best=(0,0)
            for ch in range(16):
                y=x[lo:hi,ch];cc=np.abs(signal.fftconvolve(y,template[::-1],mode='valid'))
                en=signal.fftconvolve(y*y,np.ones(len(template)),mode='valid')
                nc=cc/np.sqrt(np.maximum(en,1e-20)*np.sum(template**2));j=int(nc.argmax())
                if nc[j]>best[0]:best=(float(nc[j]),(lo+j)/fs)
            peaks.append(best)
        scale=(peaks[1][1]-peaks[0][1])/(tm['marker2']-.8);offset=peaks[0][1]-.8*scale
        s=src[tm['source']];start=offset+1.6*scale;end=start+s['duration']*scale
        rows.append(dict(tm,source_index=tm['source'],speaker=s['speaker'],text=s['text'],start=start,end=end,source=s,
            marker_correlation=[p[0] for p in peaks],time_scale=scale,
            accepted=all(p[0]>.15 for p in peaks) and abs(scale-1)<.005 and tm['returncode']==0))
    dump(ROOT/f'results/physical_rotation{rotation}.json',dict(raw=str(raw),rotation=rotation,rows=rows,sinks=sinks,
        provenance=provenance({'level':'B','natural_conversation':False,'concurrent_streams':1,'device_rotation':rotation}),
        interpretation='Sequential isolated replay, no overlap; two markers fit affine timing, no independent holdout marker.'))
    print([(s['device'],s['accepted']) for s in rows],flush=True)

def gcc_align(x,reference):
    out=[];n=len(x);nfft=signal.fftconvolve(x[:,0],x[:,0]).shape[0]
    for ch in range(x.shape[1]):
        cross=np.fft.rfft(x[:,ch],nfft)*np.conj(np.fft.rfft(x[:,reference],nfft));cross/=np.maximum(np.abs(cross),1e-10)
        c=np.fft.irfft(cross,nfft);lags=np.arange(-16,17);lag=lags[np.argmax(np.abs(c[lags%nfft]))]
        out.append(np.interp(np.arange(n)+lag,np.arange(n),x[:,ch],left=0,right=0))
    return np.stack(out,axis=1)

def evaluate():
    model=Models(diarize=False);rows=[]
    for path in sorted(ROOT.glob('results/physical_rotation*.json')):
        scene=json.loads(path.read_text());x,sr=sf.read(scene['raw'],dtype='float32',always_2d=True)
        for j,u in enumerate(scene['rows']):
            if not u['accepted']:continue
            a=max(0,int((u['start']-.1)*sr));b=min(len(x),int((u['end']+.1)*sr));clip=x[a:b]
            energy=np.mean(clip**2,axis=0);best=int(energy.argmax())
            t=time.perf_counter();aligned=gcc_align(clip,best);alignment=time.perf_counter()-t
            actions={f'mic_{ch}':(clip[:,ch],0.) for ch in range(16)}
            for k in [2,4,8,12,16]:
                t=time.perf_counter();chs=np.linspace(0,15,k,dtype=int);y=aligned[:,chs].mean(axis=1)
                actions[f'gcc_ds_{k}']=(y,alignment+time.perf_counter()-t)
            for name,(y,cost) in actions.items():
                r=model.transcribe(y);rows.append(dict(scene=path.stem,speaker=u['speaker'],device=u['device'],
                    action=name,channel_quality_selected=best,wer=errors(u['text'],r['text'])['wer'],
                    success=errors(u['text'],r['text'])['success'],hypothesis=r['text'],text=u['text'],
                    asr_seconds=r['seconds'],processing_seconds=cost,total_seconds=cost+r['seconds'],
                    oracle='reference speech boundaries / measured playback timing; no speaker direction'))
            print(path.stem,j,flush=True)
            dump(ROOT/'results/physical_actions.json',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['replay','evaluate']);p.add_argument('--rotation',type=int,default=0);a=p.parse_args()
    replay(a.rotation) if a.mode=='replay' else evaluate()
