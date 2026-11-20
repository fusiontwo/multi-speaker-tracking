"""New native-ALSA controls: small periods, explicit starts, phase, freewheel.
No existing long-form process is killed. Evidence is saved before analysis.
"""
import argparse,json,time
import numpy as np
import soundfile as sf
from scipy import signal
from common import R,PREVIOUS,discover,dump,record,audio_guard,wait_until,legacy
from alsa_native import PCM,pcm16,drain_pcm

def run(label,ds,period=240,buffer=960,backend='hw',phase=.0,reverse=False,freewheel=False):
    out=R/'results'/label
    if out.exists():raise RuntimeError('Refusing overwrite: '+label)
    out.mkdir();sinks=discover();cfg=np.load(PREVIOUS/'data/calibration/templates.npz')
    waves={};markers=[.5,2,3.5]
    for d in ds:
        y=np.zeros(5*48000,np.float32);p=signal.resample_poly(cfg['probes'][d],3,1)
        for t in markers:
            k=round(t*48000);y[k:k+len(p)]=p
            for j,f in enumerate([cfg['frequencies'][d],cfg['frequencies'][d]+71]):
                k=round((t+.35+.3*j)*48000);tt=np.arange(12000)/48000
                y[k:k+12000]=.04*np.sin(2*np.pi*f*tt)*signal.windows.tukey(len(tt),.15)
        waves[d]=pcm16(y);sf.write(out/f'device_{d:02}.wav',waves[d],48000,subtype='PCM_16')
    protocol=dict(label=label,devices=ds,device_mapping=sinks,period_requested=period,buffer_requested=buffer,backend=backend,phase=phase,reverse_trigger=reverse,freewheel=freewheel,markers=markers)
    dump(out/'protocol.json',protocol);state={};events=[]
    def playback():
        pcms={};written={};errors=[];anchor=time.monotonic();starts={}
        try:
            for d in ds:
                pcms[d]=PCM(f'{backend}:{sinks[d]["properties"]["alsa.card"]},0',period,buffer,freewheel)
                written[d]=pcms[d].write(waves[d][:pcms[d].buffer])
            launch=time.monotonic()+.15
            for i,d in enumerate(list(reversed(ds)) if reverse else ds):
                wait_until(launch+i*phase);pcms[d].start();starts[d]=time.monotonic()-anchor
            draining=set();closed=set();last_status=0
            while len(closed)<len(ds):
                now=time.monotonic()
                if now-anchor>9:raise TimeoutError('bounded playback deadline')
                if now-last_status>.25:
                    events.append(dict(time=now-anchor,pcm={str(d):dict(state=p.state(),written=written[d]) for d,p in pcms.items() if d not in closed}));last_status=now
                for d,p in pcms.items():
                    if d in closed:continue
                    if written[d]<len(waves[d]):
                        avail=p.avail()
                        if avail:
                            n=p.write(waves[d][written[d]:written[d]+min(avail,p.buffer)]);written[d]+=n
                    else:
                        if p.state()==1:
                            p.close();closed.add(d);continue
                        ret=drain_pcm(p.handle)
                        if ret==0:p.close();closed.add(d)
                        elif ret!=-11:raise RuntimeError(f'drain {d}: {ret}')
                time.sleep(.0004)
        except BaseException as e:errors.append(repr(e))
        finally:
            for p in pcms.values():
                if not p.closed:
                    try:p.close()
                    except Exception as e:errors.append(repr(e))
            state.update(anchor=anchor,elapsed=time.monotonic()-anchor,starts=starts,errors=errors,
                written=written,pcm_events={str(d):p.events for d,p in pcms.items()},monitor=events)
    import concurrent.futures as cf
    pool=cf.ThreadPoolExecutor(1);jobs=[]
    def begin():jobs.append(pool.submit(playback))
    with audio_guard():
        try:raw=record(label,9,begin);jobs[0].result()
        finally:pool.shutdown(wait=True)
    dump(out/'run.json',dict(raw=str(raw),**state))
    x,sr=sf.read(raw,dtype='float32');sos=signal.butter(4,[500,5800],fs=sr,btype='bandpass',output='sos');x=signal.sosfiltfilt(sos,x,axis=0);rows=[]
    for d in ds:
        p=signal.sosfiltfilt(sos,cfg['probes'][d]);off=state['starts'].get(d,0)
        found=[legacy.peak(x,p,t+off) for t in markers]
        rows.append(dict(device=d,markers=found,all_code_present=all(m['ncc']>.15 for m in found)))
    dump(out/'result.json',dict(protocol=protocol,rows=rows,errors=state['errors'],raw=str(raw)))
    print(label,'codes',[(r['device'],[round(m['ncc'],3) for m in r['markers']]) for r in rows],'errors',state['errors'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--suite',action='store_true');x=a.parse_args()
    plans=[('native_pair_small',[0,1],240,960,'hw',0,False,False),
           ('native_pair_reverse_trigger',[0,1],240,960,'hw',.003,True,False),
           ('native_pair_subframe_phase',[0,1],240,960,'hw',.0005,False,False),
           ('native_pair_freewheel',[0,1],240,960,'hw',0,False,True),
           ('native_pair_1ms',[0,1],48,192,'hw',0,False,False),
           ('native_pair_plughw',[0,1],240,960,'plughw',0,False,False),
           ('native_different_branches',[0,4,7],240,960,'hw',0,False,False)]
    for plan in plans if x.suite else plans[:1]:run(*plan)
