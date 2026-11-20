"""Physical falsification of concurrent replay validity, no speech-model inference."""
import concurrent.futures
import argparse
import importlib.util
import json
import subprocess
import threading
import time
import numpy as np
import soundfile as sf
from scipy import signal
from .hardware import record
from .common import ROOT,PARENT,dump,provenance

def main(matched=False):
    spec=importlib.util.spec_from_file_location('existing_playback',PARENT/'play_10_speakers.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);sinks=mod.discover_speakers('UACDemo')
    folder=ROOT/'results/hardware/scaling_stimuli';folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(991);probes=[];files=[]
    for i in range(10):
        p=signal.sosfilt(signal.butter(4,[600,5500],fs=48000,btype='bandpass',output='sos'),rng.normal(size=9600))
        p=(p/(np.abs(p).max()+1e-12)*.08*signal.windows.tukey(len(p),.4)).astype(np.float32);probes.append(signal.resample_poly(p,1,3))
        x=np.zeros(14*48000,np.float32)
        for tt in [1+i*.3,5+i*.3,9+i*.3]:x[int(tt*48000):int(tt*48000)+len(p)]=p
        path=folder/f'probe_{i}.wav';sf.write(path,np.column_stack([x,x]),48000,subtype='PCM_16');files.append(path)
    groups=([[i] for i in range(10)]+[list(range(10))]) if matched else [list(range(k)) for k in [1,2,4,6,8,10]]+[list(reversed(range(10)))]
    jobs=[];timings=[];pool=concurrent.futures.ThreadPoolExecutor(1)
    def suite():
        t0=time.perf_counter()
        for gi,devices in enumerate(groups):
            barrier=threading.Barrier(len(devices))
            def play(slot,device):
                barrier.wait();start=time.perf_counter()-t0
                cmd=['aplay','-D',f'hw:{sinks[device]["properties"]["alsa.card"]},0','--disable-resample',str(files[slot])]
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
                return dict(group=gi,concurrent=len(devices),slot=slot,device=device,start=start,end=time.perf_counter()-t0,returncode=r.returncode,stderr=r.stderr)
            with concurrent.futures.ThreadPoolExecutor(len(devices)) as ex:
                futures=[ex.submit(play,device if matched else slot,device) for slot,device in enumerate(devices)]
                timings.extend(f.result() for f in futures)
    def begin():jobs.append(pool.submit(suite))
    label='playback_matched' if matched else 'playback_scaling'
    try:raw=record(label,len(groups)*14+7,begin);jobs[0].result()
    finally:pool.shutdown()
    x,fs=sf.read(raw,always_2d=True);rows=[]
    for tm in timings:
        template=probes[tm['slot']];peaks=[]
        for tt in [1+tm['slot']*.3,5+tm['slot']*.3,9+tm['slot']*.3]:
            lo=max(0,int((tm['start']+tt-.1)*fs));hi=min(len(x),int((tm['start']+tt+.8)*fs)+len(template))
            best=(0,0,0)
            for ch in range(16):
                y=x[lo:hi,ch];cc=np.abs(signal.fftconvolve(y,template[::-1],mode='valid'))
                en=signal.fftconvolve(y*y,np.ones(len(template)),mode='valid')
                nc=cc/np.sqrt(np.maximum(en,1e-20)*np.sum(template**2));idx=int(nc.argmax())
                if nc[idx]>best[0]:best=(float(nc[idx]),(lo+idx)/fs,ch+1)
            peaks.append(dict(correlation=best[0],time=best[1],channel=best[2]))
        rows.append(dict(**tm,peaks=peaks,detected=sum(p['correlation']>.15 for p in peaks)>=2))
    dump(ROOT/f'results/audit/{label}.json',dict(provenance=provenance({'groups':groups,'peak':.08,'matched_waveforms':matched,'acceptance':'at least 2 of 3 normalized correlations > .15'}),sinks=sinks,rows=rows,raw=str(raw)))
    for gi in range(len(groups)):print(gi,len(groups[gi]),sum(r['detected'] for r in rows if r['group']==gi),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--matched',action='store_true');a=p.parse_args();main(a.matched)
