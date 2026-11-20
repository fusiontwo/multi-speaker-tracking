"""Brief, quiet coded bursts to measure all-device lifecycle/startup latency."""
import concurrent.futures as cf,json,re,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from common import R,discover,dump,audio_guard,record
from usb_dynamic_stream_scheduler import Event,Scheduler
from uma16_playback_validator import detect

def main():
    label='quiet_latency';out=R/'results'/label
    if out.exists():raise RuntimeError('Refusing overwrite')
    out.mkdir();devices=discover();top=json.loads((R/'results/topology.json').read_text())
    branches={s['index']:s['nearest_hub'] for s in top['speakers']}
    rng=np.random.default_rng(51020261105);bank={};events=[];probes=[]
    times=[.02,.15,.35,.65,1.0,1.4,1.85]
    for d in range(10):
        y=np.zeros(round(2.2*48000),np.float32)
        for k,t in enumerate(times):
            p=signal.sosfilt(signal.butter(4,[700,4500],fs=48000,btype='bandpass',output='sos'),rng.normal(size=3840))
            p=(.06*p/max(abs(p))*signal.windows.tukey(len(p),.2)).astype(np.float32)
            key=f'd{d}_m{k}';bank[key]=signal.resample_poly(p,1,3)
            a=round(t*48000);y[a:a+len(p)]=p
            probes.append(dict(id=key,device=d,within_event=t,event_id=f'd{d}',timeline_start=1+3*d+t))
        events.append(Event(f'd{d}',f'calibration_{d}',d,1+3*d,y))
    np.savez(out/'probes.npz',**bank)
    dump(out/'protocol.json',dict(seed=51020261105,devices=devices,probes=probes,volume='User-requested 25% hardware volume; no mixer changes',
         source_peak=.06,burst_seconds=.08,total_nonzero_seconds=5.6,calibration='Uncorrected startup measurement; not speech timing success'))
    profile={str(d):dict(acoustic_delay_s=0,prepare_lead_s=.05,warmup_s=0,status='uncalibrated measurement') for d in range(10)}
    scheduler=Scheduler(devices,branches,profile,diagnostic=True);pool=cf.ThreadPoolExecutor(1);jobs=[];capture={}
    def begin():
        p=next(p for p in Path('/proc/asound').glob('card*/pcm0c/sub0/status') if 'RUNNING' in p.read_text() and 'UMA' in (p.parents[2]/'id').read_text())
        status=p.read_text();m=re.search(r'trigger_time:\s*([0-9.]+)',status)
        capture.update(callback_monotonic=time.monotonic(),status=status,trigger_monotonic=float(m.group(1)) if m else None)
        jobs.append(pool.submit(scheduler.play,events,time.monotonic()+.3))
    with audio_guard():
        try:raw=record(label,34,begin);result=jobs[0].result()
        finally:pool.shutdown(wait=True)
    dump(out/'run.json',dict(raw=str(raw),capture=capture,scheduler=result))
    x,sr=sf.read(raw,dtype='float32');rows=[]
    byid={e['id']:e for e in result['events']}
    for probe in probes:
        event=byid[probe['event_id']]
        expected=event['trigger_monotonic']-capture['trigger_monotonic']+probe['within_event']
        detection=detect(x,bank[probe['id']],probe['device'],expected,lo=-.15,hi=.6)
        rows.append(dict(**probe,expected_raw_s=expected,detection=detection,
                         delay_s=detection.get('estimated_signal_start_s',expected)-expected))
    profiles={}
    for d in range(10):
        found=[r for r in rows if r['device']==d and r['detection']['present']]
        ops=byid[f'd{d}']['pcm_events'];prep=[o for o in ops if o['operation'] in ['open','hw_params','prepare']]
        profiles[str(d)]=dict(detected_markers=len(found),total_markers=len(times),
            first_detected_probe_time=min((r['within_event'] for r in found),default=None),
            median_acoustic_delay_s=float(np.median([r['delay_s'] for r in found])) if found else None,
            prepare_duration_s=sum(o['end']-o['start'] for o in prep),
            close_duration_s=sum(o['end']-o['start'] for o in ops if o['operation']=='close'),
            interpretation='One repetition per device; not a calibrated latency distribution or production-ready correction')
    dump(out/'analysis.json',dict(rows=rows,profiles=profiles,gate='matched z>=8; measured old spatial transfer; original waveform/code preserved'))
    print('QUIET_LATENCY',profiles,flush=True)

if __name__=='__main__':main()
