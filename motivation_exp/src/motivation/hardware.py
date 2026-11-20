"""Reuse the existing recorder; preserve mixer controls; acoustic replay calibration."""
import argparse
import concurrent.futures
import importlib.util
import json
import subprocess
import sys
import threading
import time
from argparse import Namespace
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from .common import ROOT, PARENT, dump, provenance

sys.path.insert(0,str(PARENT/'uma-channel-manipulation'))
from uma_recorder import alsa, capture
from uma_recorder.config import ChannelConfig

def validate(path):
    x, sr = sf.read(path,dtype='int32',always_2d=True)
    y = x.astype(np.float64)/2**31
    return dict(path=str(path),frames=len(x),channels=x.shape[1],sample_rate=sr,
        peak=np.max(np.abs(y),axis=0).tolist(),rms=np.sqrt(np.mean(y*y,axis=0)).tolist(),
        zero_fraction=np.mean(x==0,axis=0).tolist(),clip_fraction=np.mean(np.abs(y)>=.999,axis=0).tolist(),
        low_byte_zero_fraction=np.mean((x & 255)==0,axis=0).tolist(),
        identical_channel_pairs=[[a+1,b+1] for a in range(x.shape[1]) for b in range(a+1,x.shape[1]) if np.array_equal(x[:,a],x[:,b])],
        caveat='No waveform-only proof of USB packet integrity or physical microphone identity.')

def record(label, seconds, callback=None):
    card=alsa.find_card()
    controls=[f'name=Mic Capture {kind},index={i}' for kind in ('Volume','Switch') for i in (0,1)]
    config=ChannelConfig.from_source('CHANNEL_ENABLED = '+repr({i:True for i in range(1,17)}))
    args=Namespace(seconds=seconds,rate=16000,card=None,countdown=0,
                   output=ROOT/'results/hardware',label=label,channel_config=config.snapshot())
    state={}; started=False
    def progress(**kw):
        nonlocal started
        state.update(kw)
        if kw.get('phase')=='recording' and not started:
            started=True
            if callback: callback()
    with alsa.device_lock(card):
        alsa.require_idle_device(card)
        backup=[(c,alsa._control_values(card,c)) for c in controls]
        dump(ROOT/f'results/audit/{label}_mixer_backup.json',backup)
        try:
            capture._capture(args,card,config,capture.target_frames(args),progress)
        finally:
            for c,v in backup:
                subprocess.run(['amixer','-c',card['id'],'cset',c,v],check=True,capture_output=True)
            assert all(alsa._control_values(card,c)==v for c,v in backup)
    folder=Path(state['folder'])
    meta=json.loads((folder/'metadata.json').read_text())
    raw=next(folder.rglob('*raw*.wav'),None)
    if raw is None:
        raw=next(p for p in folder.rglob('*.wav') if sf.info(p).channels==16)
    report=validate(raw); report['mixer_restored']=True; report['recorder_metadata']=meta
    dump(ROOT/f'results/audit/{label}_validity.json', report)
    return raw

def calibration(seconds=65,backend='alsa'):
    spec=importlib.util.spec_from_file_location('existing_playback',PARENT/'play_10_speakers.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sinks=module.discover_speakers('UACDemo')
    if len(sinks)!=10: raise RuntimeError(f'Expected 10 playback devices, found {len(sinks)}')
    out=ROOT/'results/hardware/calibration_stimuli'; out.mkdir(parents=True,exist_ok=True)
    # Distinct time slots, repeated throughout the run. Preserve sink volumes.
    sr=48000; rng=np.random.default_rng(51016)
    files=[]; times=[]; probes=[]
    for i in range(10):
        ts=np.array([2+i*.5,20+i*.5,38+i*.5,56+i*.5])
        chirp=signal.sosfilt(signal.butter(4,[600,5500],fs=sr,btype='bandpass',output='sos'),rng.normal(size=int(.2*sr)))
        chirp=(chirp/(np.max(np.abs(chirp))+1e-12)*.08*signal.windows.tukey(len(chirp),.4)).astype(np.float32)
        probes.append(chirp)
        x=np.zeros(seconds*sr,dtype=np.float32)
        for tt in ts: x[int(tt*sr):int(tt*sr)+len(chirp)]=chirp
        p=out/f'device_{i:02d}.wav';sf.write(p,np.column_stack([x,x]),sr,subtype='PCM_16');files.append(p);times.append(ts)
    executor=concurrent.futures.ThreadPoolExecutor(10); barrier=threading.Barrier(10)
    timings=[]; futures=[]
    def play(i):
        barrier.wait(); t0=time.perf_counter()
        if backend=='alsa':
            card=sinks[i]['properties']['alsa.card']
            cmd=['aplay','-D',f'hw:{card},0','--disable-resample','--disable-softvol',str(files[i])]
        else:
            cmd=['paplay',f'--device={sinks[i]["name"]}','--volume=65536','--property=node.dont-fallback=true','--property=node.dont-reconnect=true',str(files[i])]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=seconds+15)
        return dict(device=i,command=cmd,start_monotonic=t0,end_monotonic=time.perf_counter(),returncode=p.returncode,stderr=p.stderr)
    def start():
        futures.extend(executor.submit(play,i) for i in range(10))
    try:
        raw=record('calibration',seconds+5,start)
        timings=[f.result() for f in futures]
    finally: executor.shutdown(wait=True)
    y,fs=sf.read(raw,always_2d=True)
    ref=int(np.argmax(np.mean(y*y,axis=0)))
    rows=[]
    for i,ts in enumerate(times):
        template=signal.resample_poly(probes[i],1,3)
        correlations=[]
        for ch in range(y.shape[1]):
            cc=np.abs(signal.fftconvolve(y[:,ch],template[::-1],mode='valid'))
            energy=signal.fftconvolve(y[:,ch]**2,np.ones(len(template)),mode='valid')
            correlations.append(cc/np.sqrt(np.maximum(energy,1e-20)*np.sum(template**2)))
        corr=np.max(correlations,axis=0)
        observed=[]; qualities=[]; normalized=[]
        for tt in ts:
            lo=max(0,int((tt-.5)*fs));hi=min(len(corr),int((tt+3)*fs))
            region=corr[lo:hi]; idx=lo+int(np.argmax(region)); observed.append(idx/fs)
            qualities.append(float(corr[idx]/(np.median(region)+1e-12)))
            normalized.append(float(corr[idx]))
        slope,intercept=np.polyfit(ts[:3],observed[:3],1);res=np.asarray(observed)-(slope*ts+intercept)
        rows.append(dict(device=i,expected_seconds=ts.tolist(),observed_seconds=observed,
            offset_seconds=float(intercept),drift_ppm=float((slope-1)*1e6),
            fit_residual_ms=(res*1000).tolist(),peak_to_median=qualities,normalized_correlation=normalized,
            accepted=bool(min(normalized)>.15 and max(abs(res))<.004 and timings[i]['returncode']==0)))
    dump(ROOT/f'results/audit/playback_calibration_{backend}.json',dict(provenance=provenance({'seconds':seconds,'peak':.08,'backend':backend,'first_three_fit_last_holdout':True}),
        sinks=sinks,timings=timings,reference_channel=ref+1,results=rows,
        caveat='Offset includes buffering and propagation. Drift is relative to array clock and PipeWire stream; not bare oscillator drift. No physical positions verified.'))
    print(json.dumps(rows,indent=2))

def sequential():
    """Distinguish a silent device from failure induced by concurrent USB playback."""
    spec=importlib.util.spec_from_file_location('existing_playback',PARENT/'play_10_speakers.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);sinks=mod.discover_speakers('UACDemo')
    sr=48000;t=np.arange(int(.5*sr))/sr
    probe=(.08*signal.chirp(t,500,.5,5500)*signal.windows.tukey(len(t),.2)).astype(np.float32)
    stim=np.zeros(4*sr,np.float32)
    for sec in [.5,1.5,2.5]:stim[int(sec*sr):int(sec*sr)+len(probe)]=probe
    path=ROOT/'results/hardware/sequential_probe.wav';sf.write(path,np.column_stack([stim,stim]),sr,subtype='PCM_16')
    timings=[];pool=concurrent.futures.ThreadPoolExecutor(1);jobs=[];anchor=[]
    def play():
        anchor.append(time.perf_counter())
        for i,s in enumerate(sinks):
            start=time.perf_counter()-anchor[0]
            p=subprocess.run(['aplay','-D',f'hw:{s["properties"]["alsa.card"]},0',str(path)],capture_output=True,text=True,timeout=8)
            timings.append(dict(device=i,start=start,end=time.perf_counter()-anchor[0],returncode=p.returncode,stderr=p.stderr))
    def begin():jobs.append(pool.submit(play))
    try:raw=record('sequential',48,begin);jobs[0].result()
    finally:pool.shutdown()
    y,fs=sf.read(raw,always_2d=True);template=signal.resample_poly(probe,1,3)
    corr=[]
    for ch in range(16):
        cc=np.abs(signal.fftconvolve(y[:,ch],template[::-1],mode='valid'))
        en=signal.fftconvolve(y[:,ch]**2,np.ones(len(template)),mode='valid')
        corr.append(cc/np.sqrt(np.maximum(en,1e-20)*np.sum(template**2)))
    corr=np.max(corr,axis=0);rows=[]
    for tm in timings:
        peaks=[]
        for offset in [.5,1.5,2.5]:
            a=int((tm['start']+offset)*fs);b=min(len(corr),a+int(.7*fs))
            idx=a+int(np.argmax(corr[a:b]));peaks.append(dict(time=idx/fs,correlation=float(corr[idx])))
        rows.append(dict(**tm,peaks=peaks,accepted=all(p['correlation']>.15 for p in peaks)))
    dump(ROOT/'results/audit/playback_sequential.json',dict(sinks=sinks,rows=rows,raw=str(raw),provenance=provenance({'peak':.08})))
    print(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['capture','calibrate','sequential','validate']);p.add_argument('--seconds',type=int,default=10);p.add_argument('--path');a=p.parse_args()
    if a.mode=='capture': print(record('capture',a.seconds))
    elif a.mode=='calibrate': calibration(max(a.seconds,65))
    elif a.mode=='sequential': sequential()
    else: print(json.dumps(validate(a.path),indent=2))

if __name__=='__main__': main()
