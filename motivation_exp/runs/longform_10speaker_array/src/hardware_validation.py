"""Acoustic concurrency audit. Never infer physical angle from USB enumeration."""
import concurrent.futures as cf
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np
import soundfile as sf
from scipy import signal

R = Path(__file__).resolve().parents[1]
B = R.parents[1]
sys.path.insert(0, str(B / 'src'))
from motivation import hardware as hw
hw.ROOT = R

def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2))

def discover():
    spec = importlib.util.spec_from_file_location('playback', B.parent / 'play_10_speakers.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.discover_speakers('UACDemo')

def snapshot():
    cmds = {'cards': ['cat', '/proc/asound/cards'], 'playback': ['aplay', '-l'],
            'capture': ['arecord', '-l'], 'usb_tree': ['lsusb', '-t'],
            'usb_descriptors': ['lsusb', '-v'], 'sinks': ['pactl', '-f', 'json', 'list', 'sinks'],
            'pci': ['lspci', '-nnk'], 'gpu': ['nvidia-smi'], 'memory': ['free', '-h'],
            'kernel': ['uname', '-a'], 'disk': ['df', '-h', str(R)],
            'kernel_log': ['journalctl', '-k', '--since', '-15min', '--no-pager']}
    out = {}
    for k, cmd in cmds.items():
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        out[k] = dict(command=cmd, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    out['streams'] = {str(p): p.read_text() for p in Path('/proc/asound').glob('card*/stream0')}
    out['sysfs_paths'] = {str(p): str(p.resolve()) for p in Path('/sys/class/sound').glob('card*')}
    return out

def peak(x, p, t):
    lo=max(0, int((t-.15)*16000)); hi=min(len(x), int((t+1)*16000)+len(p))
    z=x[lo:hi]
    c=signal.fftconvolve(z, p[::-1,None], mode='valid', axes=0)
    e=signal.fftconvolve(z*z, np.ones((len(p),1)), mode='valid', axes=0)
    n=abs(c)/np.sqrt(np.maximum(e,1e-20)*np.sum(p*p))
    a,ch=np.unravel_index(np.argmax(n), n.shape)
    return dict(ncc=float(n[a,ch]), time=(lo+a)/16000, channel=int(ch))

def make_stimuli():
    folder=R/'data/calibration';folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(2026110501); probes=[]
    freqs=[613,887,1153,1447,1741,2089,2441,2833,3259,3761]
    for d in range(10):
        p=signal.sosfilt(signal.butter(4,[500,5800],fs=48000,btype='bandpass',output='sos'),rng.normal(size=12000))
        p=.08*p/max(abs(p))*signal.windows.tukey(len(p),.2)
        x=np.zeros(11*48000)
        for t in [2,5,8]:x[int(t*48000):int(t*48000)+len(p)]=p
        for t in [3,6,9]:
            tt=np.arange(12000)/48000
            for k, f in enumerate([freqs[d],freqs[d]+71]):
                a=int((t+k*.3)*48000)
                x[a:a+len(tt)]=.04*np.sin(2*np.pi*f*tt)*signal.windows.tukey(len(tt),.15)
        sf.write(folder/f'device_{d:02}.wav',np.column_stack([x,x]),48000,subtype='PCM_16')
        probes.append(signal.resample_poly(p,1,3))
    np.savez(folder/'templates.npz',probes=probes,frequencies=freqs)
    return probes, freqs

def run_group(label, ds, sinks, probes, freqs, backend='alsa', buffer_us=None):
    pool=cf.ThreadPoolExecutor(len(ds)+1); jobs=[]; anchor=[]; stop=threading.Event(); monitor=[]
    barrier=threading.Barrier(len(ds))
    def watch():
        while not stop.wait(.7):
            state={'host_time':time.perf_counter()-anchor[0], 'pcm':{}}
            for d in ds:
                c=sinks[d]['properties']['alsa.card']; base=Path(f'/proc/asound/card{c}')
                for p in [base/'pcm0p/sub0/status',base/'pcm0p/sub0/hw_params',base/'stream0']:
                    try: state['pcm'][str(p)]=p.read_text()
                    except OSError as exc: state['pcm'][str(p)]=str(exc)
            monitor.append(state)
    def play(d):
        path=R/f'data/calibration/device_{d:02}.wav'
        if backend=='alsa':
            cmd=['aplay','-D',f'hw:{sinks[d]["properties"]["alsa.card"]},0','--disable-resample','--disable-channels','--disable-format','--disable-softvol','--fatal-errors','-v']
            if buffer_us:cmd += [f'--buffer-time={buffer_us}',f'--period-time={buffer_us//4}']
            cmd.append(str(path))
        else:
            cmd=['paplay',f'--device={sinks[d]["name"]}','--volume=65536','--property=node.dont-fallback=true',str(path)]
        barrier.wait();start=time.perf_counter()
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
        return dict(device=d,host_start=start-anchor[0],elapsed=time.perf_counter()-start,command=cmd,returncode=p.returncode,stderr=p.stderr)
    def begin():
        anchor.append(time.perf_counter());jobs.extend(pool.submit(play,d) for d in ds);pool.submit(watch)
    try:
        raw=hw.record(label,14,begin)
        timings=[j.result() for j in jobs]
    finally:
        stop.set();pool.shutdown(wait=True)
    dump(R/f'results/hardware/{label}_streams.json',monitor)
    x,sr=sf.read(raw);assert sr==16000 and x.shape[1]==16
    rows=[]
    for d in range(10):
        tm=next((v for v in timings if v['device']==d),None);off=tm['host_start'] if tm else 0
        markers=[peak(x,probes[d],t+off) for t in [2,5,8]]
        obs=np.array([v['time'] for v in markers]);slope,intercept=np.polyfit([2,5],obs[:2],1)
        residual=(obs[-1]-(slope*8+intercept))*1000
        present=min(v['ncc'] for v in markers)>.15
        tones=[]
        # Separate narrowband detector, evaluated independently of the code decision.
        for t in [3,6,9]:
            for k,f in enumerate([freqs[d],freqs[d]+71]):
                best=None
                for lag in np.arange(.05,.66,.025):
                    a=int((t+k*.3+off+lag)*sr);z=x[a:a+2400]
                    if len(z)!=2400:continue
                    ff,ps=signal.periodogram(z,fs=sr,window='hann',axis=0)
                    ix=abs(ff-f).argmin();power=ps[max(0,ix-1):ix+2].sum(axis=0)
                    background=np.median(ps[(abs(ff-f)>35)&(abs(ff-f)<150)],axis=0)*3+1e-30
                    ch=power.argmax();val=dict(power=float(power[ch]),snr_db=float(10*np.log10((power[ch]+1e-30)/background[ch])),channel=int(ch),lag=float(lag))
                    if best is None or val['power']>best['power']:best=val
                tones.append(best)
        rows.append(dict(device=d,requested=d in ds,markers=markers,code_present=present,offset_s=float(intercept) if present else None,
            drift_ppm=float((slope-1)*1e6) if present else None,heldout_residual_ms=float(residual) if present else None,
            code_valid=bool(present and abs(residual)<4 and tm and tm['returncode']==0),tones=tones))
    result=dict(label=label,devices=ds,backend=backend,buffer_us=buffer_us,raw=str(raw),timings=timings,rows=rows)
    dump(R/f'results/hardware/{label}.json',result)
    print('ACOUSTIC',label,'requested',ds,'code_valid',[r['device'] for r in rows if r['code_valid']],flush=True)
    return result

def main():
    dump(R/'results/audit/environment_before.json',snapshot())
    old=[B/'reports'/n for n in ['environment_audit.md','literature_review.md','metric_protocol.md','motivation_experiments.md','novelty_discovery.md']]
    old += [B/'runs/20261105_adversarial/README.md',B/'runs/20261105_adversarial/reports/05_novelty_decision.md']
    dump(R/'results/audit/prior_report_hashes.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in old})
    sinks=discover();assert len(sinks)==10;dump(R/'results/audit/devices.json',sinks)
    probes,freqs=make_stimuli()
    balanced=[0,4,7,1,5,8,2,6,9,3]
    plans=[('initial10',list(range(10)),'alsa',None)]
    plans += [(f'isolated_{d:02}',[d],'alsa',None) for d in range(10)]
    plans += [(f'scale_{n:02}',balanced[:n],'alsa',None) for n in [2,3,4,5,6,8,10]]
    plans += [('same_branch',[0,1],'alsa',None),('buffer10',list(range(10)),'alsa',500000),('pipewire10',list(range(10)),'pipewire',None)]
    dump(R/'experiments/hardware_protocol.json',dict(seed=2026110501,plans=plans,ncc_threshold=.15,holdout_residual_ms=4,source_peak=.08,
         tone_rule='All six tone bursts SNR>10dB and power > isolated -20dB; independent from code decision',capture_rate=16000,playback_rate=48000))
    results=[]
    for label,ds,backend,buffer_us in plans:
        results.append(run_group(label,ds,sinks,probes,freqs,backend,buffer_us));dump(R/'results/hardware/runs.json',results)
    dump(R/'results/audit/environment_after.json',snapshot())

if __name__=='__main__':main()
