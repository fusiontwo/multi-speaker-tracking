"""All ten device turn-taking plus branch overlap controls at quiet volume.

Engineering probes only; not a ten-person conversation. Every requested overlap
is submitted unchanged even when the empirical capacity predicts failure.
"""
import concurrent.futures as cf,json,time
import numpy as np
import soundfile as sf
from scipy import signal
from common import R,discover,dump,audio_guard,record
from usb_dynamic_stream_scheduler import Event,Scheduler
from lifecycle_experiments import capture_clock
from uma16_playback_validator import matched_curve,prepare_template

def main():
    label='quiet_dynamic_v1';out=R/'results'/label;out.mkdir(exist_ok=False)
    devices=discover();top=json.loads((R/'results/topology.json').read_text());branches={s['index']:s['nearest_hub'] for s in top['speakers']}
    rng=np.random.default_rng(51052);bank={};events=[];marks=[]
    cases=[(f'turn_r{r}_d{d}',[d]) for r in range(2) for d in range(10)]
    cases += [('overlap_cross2',[0,4]),('overlap_cross3',[0,4,7]),('overlap_same2',[0,1]),('overlap_four',[0,1,4,7])]
    profile={str(d):dict(acoustic_delay_s=.065,prepare_lead_s=.05,warmup_s=2,close_guard_s=.05,validated=False,
                       provenance='2 s preroll verified on device 0; all-device validation in this run') for d in range(10)}
    for ci,(case,ids) in enumerate(cases):
        for d in ids:
            y=np.zeros(round(.8*48000),np.float32);eid=f'{case}_d{d}'
            for k,within in enumerate([.02,.25,.52]):
                p=signal.sosfilt(signal.butter(4,[700,4500],fs=48000,btype='bandpass',output='sos'),rng.normal(size=5760))
                p=(.06*p/max(abs(p))*signal.windows.tukey(len(p),.2)).astype(np.float32)
                key=f'{eid}_m{k}';bank[key]=signal.resample_poly(p,1,3);a=round(within*48000);y[a:a+len(p)]=p
                marks.append(dict(key=key,event=eid,device=d,case=case,within=within))
            events.append(Event(eid,f'engineering_probe_device_{d}',d,3+3.3*ci,y))
    np.savez(out/'probes.npz',**bank)
    dump(out/'protocol.json',dict(seed=51052,source_peak=.06,hardware_volume='25%, unchanged',marks=marks,cases=cases,devices=devices,
        total_seconds=3+len(cases)*3.3,profile=profile,not_a_conversation=True))
    scheduler=Scheduler(devices,branches,profile,diagnostic=True);pool=cf.ThreadPoolExecutor(1);jobs=[];capture={}
    def begin():
        capture.update(capture_clock());jobs.append(pool.submit(scheduler.play,events,time.monotonic()+.3))
    with audio_guard():
        try:raw=record(label,5+len(cases)*3.3,begin);result=jobs[0].result()
        finally:pool.shutdown(wait=True)
    dump(out/'run.json',dict(raw=str(raw),capture=capture,scheduler=result))
    analyze(out)

def analyze(out):
    run=json.loads((out/'run.json').read_text());prot=json.loads((out/'protocol.json').read_text());bank=np.load(out/'probes.npz');x,sr=sf.read(run['raw'],dtype='float32');rows=[]
    byid={e['id']:e for e in run['scheduler']['events']};rng=np.random.default_rng(51053)
    # Crop around each event: avoids a full 84 s convolution for every marker.
    for m in prot['marks']:
        ev=byid[m['event']]
        if 'trigger_monotonic' not in ev:continue
        expected=ev['trigger_monotonic']-run['capture']['trigger_monotonic']+2+m['within']+.065
        a=max(0,round((expected-.25)*sr));b=min(len(x),round((expected+.5)*sr));xx=x[a:b];relative=expected-a/sr
        template=prepare_template(bank[m['key']],m['device']);z=matched_curve(xx,template)
        left=round((relative-.008-.008)*sr);right=round((relative-.008+.008)*sr)
        i=left+int(np.argmax(abs(z[left:right])));peak=float(abs(z[i]))
        # An untransmitted independent code is tested at the same expected time.
        fake=rng.normal(size=len(bank[m['key']])).astype(np.float32)
        zz=matched_curve(xx,prepare_template(fake,m['device']));negative=float(max(abs(zz[left:right])))
        found=peak>=12 and peak>=1.8*negative
        rows.append(dict(**m,matched_z=peak,absent_code_z=negative,present=found,
            timing_error_s=a/sr+i/sr+.008-expected,expected_raw_s=expected,
            gate='z>=12, target/independent absent-code>=1.8, peak within calibrated +/-8ms search; provisional quiet engineering gate'))
    cases={case:dict(requested=ids,detected=[d for d in ids if sum(r['present'] for r in rows if r['case']==case and r['device']==d)>=2],
                    marker_count=sum(r['present'] for r in rows if r['case']==case)) for case,ids in prot['cases']}
    dump(out/'analysis.json',dict(rows=rows,cases=cases));print(json.dumps(cases),flush=True)

if __name__=='__main__':main()
