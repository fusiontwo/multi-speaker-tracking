"""Short quiet interventions; every submitted sample and timing is archived.

No volume change, resets, rebinds, or system-wide settings. Prepare-only versus
active silence distinguishes setup lead from actual endpoint warm-up.
"""
import concurrent.futures as cf,json,re,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from common import R,discover,dump,audio_guard,record,wait_until
from alsa_native import PCM,pcm16
from uma16_playback_validator import matched_curve,prepare_template

def capture_clock():
    p=next(p for p in Path('/proc/asound').glob('card*/pcm0c/sub0/status') if 'RUNNING' in p.read_text() and 'UMA' in (p.parents[2]/'id').read_text())
    s=p.read_text();return dict(trigger_monotonic=float(re.search(r'trigger_time:\s*([0-9.]+)',s).group(1)),status=s,callback_monotonic=time.monotonic())

def feed(p,data,deadline):
    count=p.write(data[:p.buffer]);wait_until(deadline);p.start();started=time.monotonic()
    while count<len(data):
        n=p.avail()
        if n:count+=p.write(data[count:count+min(n,p.buffer)])
        else:time.sleep(.0005)
    p.drain(3)
    return dict(trigger_monotonic=started,submitted_frames=count,deadline_error_s=started-deadline)

def main():
    label='quiet_lifecycle_v1';out=R/'results'/label
    out.mkdir(exist_ok=False);devices=discover();rng=np.random.default_rng(51041)
    conditions=[('cold',0,0,False),('prepare_lead_2s',2,0,False),('silent_preroll_2s',.05,2,False),
                ('retained_handle_restart',.05,0,True),('close_reopen_100ms',.05,0,False)]
    bank={};jobspec=[];t=1
    for name,lead,warm,reuse in conditions:
        audio=np.zeros(round(2.4*48000),np.float32);marks=[]
        for k,pos in enumerate([.02,.3,.7,1.2,1.85]):
            p=signal.sosfilt(signal.butter(4,[700,4500],fs=48000,btype='bandpass',output='sos'),rng.normal(size=5760))
            p=(.06*p/max(abs(p))*signal.windows.tukey(len(p),.2)).astype(np.float32)
            key=f'{name}_{k}';bank[key]=signal.resample_poly(p,1,3);audio[round(pos*48000):round(pos*48000)+len(p)]=p
            marks.append(dict(key=key,within=pos,device=0))
        # Last two cases first activate the amplifier with a silent warm-up stream.
        priming=3 if name in ['retained_handle_restart','close_reopen_100ms'] else 0
        jobspec.append(dict(name=name,start=t+lead+warm+priming,lead=lead,warmup=warm,reuse=reuse,priming=priming,marks=marks,audio=audio))
        t+=lead+warm+priming+3.3
    np.savez(out/'probes.npz',**bank)
    dump(out/'protocol.json',dict(seed=51041,device=devices[0],volume='unchanged quiet 25%',peak=.06,conditions=[{k:v for k,v in s.items() if k!='audio'} for s in jobspec]))
    logs=[];capture={};pool=cf.ThreadPoolExecutor(1);futures=[]
    def worker(epoch):
        for s in jobspec:
            log=dict(name=s['name'],errors=[]);p=None
            try:
                target=epoch+s['start'];wait_until(target-s['warmup']-s['lead']-s['priming'])
                p=PCM(f'hw:{devices[0]["properties"]["alsa.card"]},0')
                if s['priming']:
                    log['prime']=feed(p,np.zeros((round(2.6*48000),2),np.int16),time.monotonic()+.02)
                    if s['reuse']:p.prepare()
                    else:
                        p.close();log['prime_pcm_events']=p.events
                        wait_until(target-s['lead']);p=PCM(f'hw:{devices[0]["properties"]["alsa.card"]},0')
                data=pcm16(s['audio'])
                if s['warmup']:data=np.concatenate([np.zeros((round(s['warmup']*48000),2),np.int16),data])
                log.update(feed(p,data,target-s['warmup']));log['warmup']=s['warmup']
            except BaseException as exc:log['errors'].append(repr(exc))
            finally:
                if p:
                    p.close();log['pcm_events']=p.events
                logs.append(log)
        return logs
    def begin():
        capture.update(capture_clock());futures.append(pool.submit(worker,time.monotonic()+.3))
    with audio_guard():
        try:raw=record(label,t+2,begin);futures[0].result()
        finally:pool.shutdown(wait=True)
    dump(out/'run.json',dict(raw=str(raw),capture=capture,events=logs))
    analyze(out)

def analyze(out):
    run=json.loads((out/'run.json').read_text());protocol=json.loads((out/'protocol.json').read_text());bank=np.load(out/'probes.npz');x,sr=sf.read(run['raw'],dtype='float32');rows=[]
    for spec,ev in zip(protocol['conditions'],run['events']):
        if 'trigger_monotonic' not in ev:continue
        for m in spec['marks']:
            expected=ev['trigger_monotonic']-run['capture']['trigger_monotonic']+spec['warmup']+m['within']
            z=matched_curve(x,prepare_template(bank[m['key']],m['device']))
            a=max(0,round((expected-.1)*16000));b=min(len(z),round((expected+.3)*16000));i=a+int(np.argmax(abs(z[a:b])))
            # Decoys use the same waveform/template in unrelated time windows.
            decoys=[]
            for offset in [-1,-.5,.5,1,2.7]:
                aa=round((expected+offset)*16000);bb=aa+round(.4*16000)
                if aa>=0 and bb<len(z):decoys.append(float(max(abs(z[aa:bb]))))
            rows.append(dict(condition=spec['name'],within=m['within'],z=float(abs(z[i])),delay_s=i/16000+.008-expected,negative_window_max_z=max(decoys,default=None)))
    dump(out/'analysis.json',dict(rows=rows,note='Diagnostic z score; compare target-aligned delay with decoy peaks. No automatic success from z alone.'))
    print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
