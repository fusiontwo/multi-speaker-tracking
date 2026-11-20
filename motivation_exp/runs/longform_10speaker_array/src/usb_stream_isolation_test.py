"""Ten open persistent streams: disjoint audible slots followed by acoustic overlap.
Designed to distinguish acoustic masking from loss/misrouting under stream concurrency.
"""
import argparse,concurrent.futures as cf,json,subprocess,threading,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from hardware_validation import R,hw,discover,dump,peak

def tone_measure(x,sr,f,start):
    best=None
    for lag in np.arange(.05,.7,.02):
        a=int((start+lag)*sr);z=x[a:a+2400]
        ff,ps=signal.periodogram(z,fs=sr,window='hann',axis=0);ix=abs(ff-f).argmin()
        power=ps[max(0,ix-1):ix+2].sum(0);noise=np.median(ps[(abs(ff-f)>35)&(abs(ff-f)<150)],axis=0)*3+1e-30;ch=int(power.argmax())
        q=dict(power=float(power[ch]),snr_db=float(10*np.log10((power[ch]+1e-30)/noise[ch])),channel=ch,lag=float(lag))
        if best is None or q['power']>best['power']:best=q
    return best

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--label',default='usb_stream_isolation')
    parser.add_argument('--without-trace',action='store_true')
    parser.add_argument('--devices-json')
    args=parser.parse_args()
    if not args.label.replace('_','').isalnum():raise ValueError('Invalid label')
    out=R/'results'/args.label;out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise RuntimeError('Refusing to overwrite experiment')
    if not args.without_trace and not (R/'results/usb_packet_trace/READY').exists():raise RuntimeError('USB trace collector is not ready')
    sinks=discover();assert len(sinks)==10
    if args.devices_json:
        desired=json.loads(Path(args.devices_json).read_text())['devices']
        actual={s['properties']['device.bus_path']:s for s in sinks}
        sinks=[actual[s['properties']['device.bus_path']] for s in desired]
    cfg=np.load(R/'data/calibration/templates.npz');probes=cfg['probes'];freqs=cfg['frequencies'];files=[]
    for d in range(10):
        y=np.zeros(25*48000,np.float32);p=signal.resample_poly(probes[d],3,1).astype(np.float32);slot=2+1.2*d
        for t in [slot,16,19,22]:
            a=round(t*48000);y[a:a+len(p)]=p
        for t in [slot+.4,17,20,23]:
            tt=np.arange(12000)/48000
            for k,f in enumerate([freqs[d],freqs[d]+71]):
                a=round((t+.3*k)*48000);y[a:a+12000]=.04*np.sin(2*np.pi*f*tt)*signal.windows.tukey(len(tt),.15)
        path=out/f'device_{d:02}.wav';sf.write(path,np.repeat(y[:,None],2,axis=1),48000,subtype='PCM_16');files.append(path)
    protocol=dict(devices=sinks,usb_trace_requested=not args.without_trace,open_stream_count=10,slots=[2+1.2*d for d in range(10)],overlap_code_times=[16,19,22],overlap_tone_times=[17,20,23],
        playback_s=25,capture_s=29,playback_hardware_volume='100%, reported -0.94dB',capture_rate=16000,playback_rate=48000,
        interpretation='During each early slot, exactly one source is nonzero while ten ALSA streams stay open. Physical cabinet listening not yet performed.')
    dump(out/'protocol.json',protocol);pool=cf.ThreadPoolExecutor(11);barrier=threading.Barrier(10);anchor=[];jobs=[];stop=threading.Event();monitor=[]
    def watch():
        while not stop.wait(.5):
            row=dict(host_time=time.perf_counter()-anchor[0],pcm={})
            for d,s in enumerate(sinks):
                c=s['properties']['alsa.card']
                for p in [Path(f'/proc/asound/card{c}/pcm0p/sub0/status'),Path(f'/proc/asound/card{c}/pcm0p/sub0/hw_params'),Path(f'/proc/asound/card{c}/stream0')]:
                    try:row['pcm'][str(p)]=p.read_text()
                    except OSError as e:row['pcm'][str(p)]=str(e)
            monitor.append(row)
    def play(d):
        time.sleep(1);barrier.wait();start=time.perf_counter()
        cmd=['aplay','-D',f'hw:{sinks[d]["properties"]["alsa.card"]},0','--disable-resample','--disable-format','--disable-channels','--disable-softvol','--fatal-errors','-v',str(files[d])]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=35)
        return dict(device=d,host_start=start-anchor[0],elapsed=time.perf_counter()-start,returncode=p.returncode,stderr=p.stderr,command=cmd)
    def begin():
        anchor.append(time.perf_counter())
        if not args.without_trace:(R/'experiments/usb_trace_start.signal').write_text(str(time.time()))
        jobs.extend(pool.submit(play,d) for d in range(10));pool.submit(watch)
    try:raw=hw.record(args.label,29,begin);timings=[j.result() for j in jobs]
    finally:stop.set();pool.shutdown(wait=True)
    dump(out/'streams.json',monitor);dump(out/'run_metadata.json',dict(raw=str(raw),timings=timings))
    x,sr=sf.read(raw,dtype='float32',always_2d=True);rows=[]
    for tm in timings:
        d=tm['device'];slot=protocol['slots'][d];off=tm['host_start'];code=peak(x,probes[d],slot+off)
        tones=[tone_measure(x,sr,float(freqs[d]+71*k),slot+.4+.3*k+off) for k in range(2)]
        isolated=json.loads((R/f'results/hardware/isolated_{d:02}.json').read_text())['rows'][d]
        ratios=[10*np.log10((v['power']+1e-30)/(isolated['tones'][k]['power']+1e-30)) for k,v in enumerate(tones)]
        overlap=[peak(x,probes[d],t+off) for t in [16,19,22]]
        rows.append(dict(device=d,slot_code=code,slot_tones=tones,slot_tone_relative_to_old_isolated_db=ratios,
            slot_code_present=code['ncc']>.15,slot_tone_present=bool(all(v['snr_db']>10 for v in tones) and min(ratios)>-20),
            overlap_markers=overlap,overlap_code_present=min(z['ncc'] for z in overlap)>.15))
    result=dict(protocol=protocol,raw=str(raw),timings=timings,rows=rows)
    dump(out/'result.json',result);print('SLOT_RESULT',[(r['device'],r['slot_code_present'],r['slot_tone_present'],r['overlap_code_present']) for r in rows],flush=True)

if __name__=='__main__':main()
