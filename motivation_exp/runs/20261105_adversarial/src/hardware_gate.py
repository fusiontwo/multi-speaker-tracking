"""Current-hardware check, isolated and overlapping codes; original artifacts untouched."""
import os, sys, json, time, re, subprocess, importlib.util, concurrent.futures, threading
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
BASE=Path(__file__).resolve().parents[3]
RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'src'))
from motivation import hardware as hw
from motivation.common import dump
hw.ROOT=RUN
SEED=20261105

def discover():
    spec=importlib.util.spec_from_file_location('playback',BASE.parent/'play_10_speakers.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.discover_speakers('UACDemo')

def suite():
    sinks=discover()
    if len(sinks)!=10: raise RuntimeError(f'Expected 10 independent devices, found {len(sinks)}')
    dump(RUN/'results/audit/devices.json',sinks)
    stimdir=RUN/'results/hardware/stimuli';stimdir.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED);probes=[];files=[];sr=48000
    for d in range(10):
        p=signal.sosfilt(signal.butter(4,[500,5800],btype='bandpass',fs=sr,output='sos'),rng.normal(size=11520))
        p=.08*p/max(abs(p))*signal.windows.tukey(len(p),.25)
        probes.append(signal.resample_poly(p,1,3));x=np.zeros(sr*16)
        for t in [1+d*.3,6,8.5,11,13.5]:
            a=int(t*sr);x[a:a+len(p)]=p
        path=stimdir/f'device_{d:02}.wav';sf.write(path,np.column_stack([x,x]),sr,subtype='PCM_16');files.append(path)
    np.savez(stimdir/'templates_16k.npz',probes=np.array(probes))
    groups=[[i] for i in range(10)]+[list(range(k)) for k in [2,4,6,8,10]]+[list(reversed(range(10)))]
    dump(RUN/'experiments/h00_protocol.json',dict(seed=SEED,groups=groups,sample_rate_capture=16000,sample_rate_playback=48000,peak_digital=.08,
        marker_times=[6,8.5,11,13.5],calibration='first three overlapping markers',holdout='fourth overlapping marker',
        note='Short-run gate only; not long-duration oscillator or packet-integrity proof. Device index is USB-path sort, NOT physical angle.'))
    allruns=[]
    for gi,devices in enumerate(groups):
        tag=f'h00_{gi:02}_n{len(devices)}'; timings=[];futures=[]
        barrier=threading.Barrier(len(devices));pool=concurrent.futures.ThreadPoolExecutor(len(devices));anchor=[]
        def play(d):
            barrier.wait();start=time.perf_counter()
            cmd=['aplay','-D',f'hw:{sinks[d]["properties"]["alsa.card"]},0','--disable-resample','--disable-softvol',str(files[d])]
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=24)
            return dict(device=d,host_start_relative=start-anchor[0],elapsed=time.perf_counter()-start,returncode=r.returncode,stderr=r.stderr,command=cmd)
        def begin():
            anchor.append(time.perf_counter());futures.extend(pool.submit(play,d) for d in devices)
        t0=time.perf_counter()
        try:
            raw=hw.record(tag,18,begin)
            timings=[f.result() for f in futures]
        finally: pool.shutdown(wait=True)
        row=dict(group=gi,devices=devices,raw=str(raw),timings=timings,wall_seconds=time.perf_counter()-t0)
        dump(RUN/f'results/hardware/{tag}.json',row);allruns.append(row)
        dump(RUN/'results/hardware/runs.json',allruns)
        print('COMPLETED',tag,[t['returncode'] for t in timings],flush=True)
    return allruns

if __name__=='__main__':suite()
