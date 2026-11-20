"""User-requested 100% hardware-volume retest, with exact mixer restoration.

Stock aplay, existing validated 16-channel recorder, fresh sysfs routing audit.
Both disjoint audible slots with all streams open and true overlap are tested.
"""
import argparse,concurrent.futures as cf,fcntl,hashlib,json,re,subprocess,sys,threading,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'src'))
from common import R,discover,record

def dump(path,value):path.write_text(json.dumps(value,indent=2))
def values(card,control):
    text=subprocess.check_output(['amixer','-c',str(card),'cget',control],text=True)
    return re.search(r': values=(.*)',text).group(1).strip()
def setvalues(card,control,value):
    subprocess.run(['amixer','-c',str(card),'cset',control,value],check=True,capture_output=True,text=True)
def require_idle():
    busy={str(p):p.read_text() for p in Path('/proc/asound').glob('card*/pcm*/sub*/status') if not p.read_text().startswith('closed')}
    if busy:raise RuntimeError(f'Existing audio use; will not stop it: {busy}')

def prepare(out):
    rng=np.random.default_rng(5101110);probes=[]
    freqs=[613,887,1153,1447,1741,2089,2441,2833,3259,3761]
    events={};files={}
    for d in range(10):
        p=signal.sosfilt(signal.butter(4,[650,4800],fs=48000,btype='bandpass',output='sos'),rng.normal(size=19200))
        p=.06*p/max(abs(p))*signal.windows.tukey(len(p),.2)
        for kind,duration,marks in [('solo',4,[2.,3.]),('concurrent',18,[2.+.85*d,12.,14.,16.])]:
            y=np.zeros(duration*48000,np.float32)
            for t in marks:
                j=round(t*48000);y[j:j+len(p)]=p
                tt=np.arange(9600)/48000;tone=.025*np.sin(2*np.pi*freqs[d]*tt)*signal.windows.tukey(len(tt),.2)
                j=round((t+.5)*48000);y[j:j+len(tone)]=tone
            path=out/f'{kind}_{d:02}.wav';sf.write(path,np.repeat(y[:,None],2,axis=1),48000,subtype='PCM_16')
            events[f'{kind}_{d}']=marks;files[f'{kind}_{d}']=str(path)
        actual,_=sf.read(files[f'solo_{d}'],dtype='float32')
        probes.append(signal.resample_poly(actual[96000:115200,0],1,3))
    np.savez(out/'probes.npz',probes=np.array(probes),frequencies=freqs)
    return files,events

def capture_trial(out,label,indices,files,devices,seconds):
    case=out/label;case.mkdir();jobs=[];capture={};monitor=[];stop=threading.Event()
    barrier=threading.Barrier(len(indices));pool=cf.ThreadPoolExecutor(len(indices)+1)
    def play(d):
        barrier.wait();start=time.monotonic()
        cmd=['aplay','-D',f'hw:{devices[d]["properties"]["alsa.card"]},0','--disable-resample',
             '--disable-format','--disable-channels','--disable-softvol','--fatal-errors','-v',files[d]]
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=seconds+3)
        return dict(device=d,command=cmd,start_monotonic=start,end_monotonic=time.monotonic(),returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
    def watch():
        while not stop.wait(.05):
            row=dict(monotonic=time.monotonic(),devices={})
            for d in indices:
                card=devices[d]['properties']['alsa.card'];base=Path(f'/proc/asound/card{card}/pcm0p/sub0')
                row['devices'][str(d)]={name:(base/name).read_text() for name in ['status','hw_params']}
            monitor.append(row)
    def begin():
        status=next(p for p in Path('/proc/asound').glob('card*/pcm0c/sub0/status') if 'RUNNING' in p.read_text() and 'UMA' in (p.parents[2]/'id').read_text())
        s=status.read_text();capture.update(status=s,trigger_monotonic=float(re.search(r'trigger_time:\s*([\d.]+)',s).group(1)))
        jobs.extend(pool.submit(play,d) for d in indices);pool.submit(watch)
    try:
        raw=record('normal100_'+label,seconds,begin);players=[j.result() for j in jobs]
    finally:stop.set();pool.shutdown(wait=True)
    dump(case/'run.json',dict(raw=str(raw),capture=capture,players=players,monitor=monitor))
    if any(p['returncode'] for p in players):raise RuntimeError('A stock player failed; see raw logs')
    print(label,'captured',raw,flush=True)

def run(out):
    out.mkdir(exist_ok=False);files,events=prepare(out);devices=discover();assert len(devices)==10
    checked=[]
    for d,s in enumerate(devices):
        card=s['properties']['alsa.card'];node=Path(f'/sys/class/sound/card{card}/device').resolve().parent
        assert (node/'idVendor').read_text().strip()=='4c4a'
        ports=s['properties']['device.bus_path'].split('-usb-0:')[1].split(':')[0]
        assert node.name.split('-',1)[1]==ports
        checked.append(dict(index=d,card=card,path=node.name,bus=(node/'busnum').read_text().strip(),address=(node/'devnum').read_text().strip()))
    assert len({x['path'] for x in checked})==10
    require_idle();backup=[]
    for s in devices:
        card=s['properties']['alsa.card']
        for c in ["name=PCM Playback Volume","name=PCM Playback Switch"]:
            backup.append(dict(card=card,control=c,values=values(card,c)))
    dump(out/'protocol.json',dict(devices=devices,sysfs_mapping=checked,events=events,seed=5101110,
        requested_hardware_volume_percent=100,source_code_peak=.06,source_tone_peak=.025,
        unchanged_dry_audio_across_solo_and_concurrent=True,mixer_backup=backup,
        phases=['10 independent solo controls','ten persistent streams with separate audible slots','ten concurrent independent probes and tones'],
        capture='UMA16 native16k S32_LE 16 channels; prior switches restored after capture',
        input_hashes={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files.values()}))
    restored=[]
    try:
        for s in devices:
            card=s['properties']['alsa.card']
            subprocess.run(['amixer','-c',card,'sset','PCM','100%','unmute'],check=True,capture_output=True)
        dump(out/'mixer_during.json',{s['properties']['alsa.card']:subprocess.check_output(['amixer','-c',s['properties']['alsa.card'],'sget','PCM'],text=True) for s in devices})
        for d in range(10):
            require_idle();capture_trial(out,f'solo_{d:02}',[d],{d:files[f'solo_{d}']},devices,5.5)
        require_idle();capture_trial(out,'concurrent',list(range(10)),{d:files[f'concurrent_{d}'] for d in range(10)},devices,20)
        dump(out/'completion.json',dict(completed=True))
    finally:
        for b in backup:
            try:
                setvalues(b['card'],b['control'],b['values'])
                restored.append(dict(**b,restored=values(b['card'],b['control'])==b['values']))
            except Exception as e:restored.append(dict(**b,restored=False,error=repr(e)))
        dump(out/'restoration.json',restored)
        print('Mixer restored',all(x['restored'] for x in restored),flush=True)

def score(x,p,sr,expected):
    left=max(0,round((expected-.1)*sr));right=min(len(x),round((expected+.8)*sr)+len(p))
    z=x[left:right];c=signal.fftconvolve(z,p[::-1,None],mode='valid',axes=0)
    e=signal.fftconvolve(z*z,np.ones((len(p),1)),mode='valid',axes=0)
    n=abs(c)/np.sqrt(np.maximum(e,1e-20)*np.sum(p*p));i,ch=np.unravel_index(np.argmax(n),n.shape)
    return dict(ncc=float(n[i,ch]),time_s=(left+i)/sr,channel=int(ch),delay_s=(left+i)/sr-expected)

def tone(x,sr,f,expected):
    best=None
    for lag in np.arange(-.05,.7,.01):
        k=round((expected+lag)*sr);z=x[k:k+1600]
        if len(z)!=1600:continue
        ff,p=signal.periodogram(z,fs=sr,window='hann',axis=0)
        power=p[abs(ff-f)<20].sum(axis=0);background=np.median(p[(abs(ff-f)>45)&(abs(ff-f)<160)],axis=0)*sum(abs(ff-f)<20)+1e-30
        ch=int(np.argmax(power));r=dict(power=float(power[ch]),snr_db=float(10*np.log10((power[ch]+1e-30)/background[ch])),time_s=k/sr,channel=ch)
        if best is None or r['power']>best['power']:best=r
    return best

def analyze(out):
    assert (out/'completion.json').exists()
    protocol=json.loads((out/'protocol.json').read_text());bank=np.load(out/'probes.npz');sos=signal.butter(4,[650,4800],fs=16000,btype='bandpass',output='sos')
    rows=[];validity=[];solos={}
    for label in [f'solo_{d:02}' for d in range(10)]+['concurrent']:
        run=json.loads((out/label/'run.json').read_text());x,sr=sf.read(run['raw'],dtype='float32',always_2d=True)
        validity.append(dict(label=label,raw=run['raw'],frames=len(x),channels=x.shape[1],sample_rate=sr,clip_samples=int(np.sum(abs(x)>=.999)),silent_channels=np.flatnonzero(np.max(abs(x),axis=0)==0).tolist()))
        xx=signal.sosfiltfilt(sos,x,axis=0)
        for pl in run['players']:
            d=pl['device'];starts=[re.search(r'trigger_time:\s*([\d.]+)',m['devices'][str(d)]['status']) for m in run['monitor'] if str(d) in m['devices'] and 'state: RUNNING' in m['devices'][str(d)]['status']]
            starts=[float(m.group(1)) for m in starts if m and float(m.group(1))>0]
            if not starts:raise RuntimeError('No actual ALSA playback trigger captured')
            offset=starts[0]-run['capture']['trigger_monotonic'];kind='concurrent' if label=='concurrent' else 'solo'
            marks=protocol['events'][f'{kind}_{d}'];p=signal.sosfiltfilt(sos,bank['probes'][d])
            codes=[score(xx,p,sr,offset+t) for t in marks];tones=[tone(x,sr,float(bank['frequencies'][d]),offset+t+.5) for t in marks]
            row=dict(label=label,device=d,offset_s=offset,codes=codes,tones=tones,process_returncode=pl['returncode'])
            if kind=='solo':
                row['control_pass']=min(v['ncc'] for v in codes)>.15 and min(v['snr_db'] for v in tones)>10
                solos[d]=row
            else:
                base=np.median([v['power'] for v in solos[d]['tones']])
                for v in tones:v['relative_to_solo_db']=float(10*np.log10((v['power']+1e-30)/(base+1e-30)))
                row['slot_code_present']=codes[0]['ncc']>.15
                row['slot_tone_present']=tones[0]['snr_db']>10 and tones[0]['relative_to_solo_db']>-20
                row['overlap_code_present']=min(v['ncc'] for v in codes[1:])>.15
                row['overlap_tone_present']=all(v['snr_db']>10 and v['relative_to_solo_db']>-20 for v in tones[1:])
            rows.append(row)
    good=[r for r in rows if r['label']=='concurrent' and r['slot_code_present'] and r['slot_tone_present'] and r['overlap_code_present'] and r['overlap_tone_present']]
    run=json.loads((out/'concurrent/run.json').read_text())
    running=max(sum('state: RUNNING' in v['status'] for v in m['devices'].values()) for m in run['monitor'])
    result=dict(rows=rows,validity=validity,solo_controls_passed=sum(r['control_pass'] for r in solos.values()),
        independent_devices_confirmed=[r['device'] for r in good],max_observed_concurrent_running_pcm=running,
        gate='Code NCC>0.15; tone SNR>10dB and power above current solo -20dB, required in disjoint slot and all three overlap repetitions',
        limitation='Short diagnostic; non-detection is not direct proof of cabinet silence. Shared UMA sensor. No 30-minute stability claim.')
    dump(out/'analysis.json',result)
    print(json.dumps(dict(solo_controls_passed=result['solo_controls_passed'],independent_devices_confirmed=result['independent_devices_confirmed'],max_observed_concurrent_running_pcm=running)),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['run','analyze']);ap.add_argument('out',type=Path);a=ap.parse_args()
    if a.mode=='run':
        with (R/'experiments/audio.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a.out.resolve())
    else:analyze(a.out.resolve())
