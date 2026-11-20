"""Reversible UMA16v2 capability and live attenuation measurements.

No firmware writes, HID guesses, driver changes, or speaker-volume increases.
Raw hw capture; original ALSA controls restored after each experiment stage.
"""
import argparse,contextlib,ctypes as c,ctypes.util,fcntl,hashlib,json,re,subprocess,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal

R=Path(__file__).resolve().parents[1]
CONTROLS=[f'name=Mic Capture {kind},index={i}' for kind in ['Volume','Switch'] for i in [0,1]]
PLAYBACK=[f'name=UMA16v2  Playback {kind},index={i}' for kind in ['Volume','Switch'] for i in [0,1]]
def dump(path,obj):path.write_text(json.dumps(obj,indent=2))
def cmd(args):return subprocess.run(args,capture_output=True,text=True,timeout=10)
def text(args):
    p=cmd(args)
    if p.returncode:raise RuntimeError(p.stderr)
    return p.stdout
def find_card():
    hits=[p.parent.name[4:] for p in Path('/proc/asound').glob('card*/id') if p.read_text().strip()=='UMA16v2']
    assert len(hits)==1
    return hits[0]
def read_control(card,control):
    s=text(['amixer','-c',card,'cget',control])
    return re.search(r': values=(.*)',s).group(1).strip()
def write_control(card,control,value):
    p=cmd(['amixer','-c',card,'cset',control,value])
    if p.returncode:raise RuntimeError(p.stderr)
    return re.search(r': values=(.*)',p.stdout).group(1).strip()
def idle():
    busy={str(p):p.read_text() for p in Path('/proc/asound').glob('card*/pcm*/sub*/status') if not p.read_text().startswith('closed')}
    if busy:raise RuntimeError(f'Existing recording/playback is active: {busy}')
@contextlib.contextmanager
def protected(label):
    card=find_card();idle()
    with (R/'audio.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        backup={x:read_control(card,x) for x in CONTROLS+PLAYBACK}
        dump(R/'results'/f'{label}_backup.json',dict(card=card,controls=backup))
        try:yield card
        finally:
            restored=[]
            for control,value in backup.items():
                try:
                    write_control(card,control,value)
                    restored.append(dict(control=control,restored=read_control(card,control)==value))
                except Exception as e:restored.append(dict(control=control,restored=False,error=repr(e)))
            dump(R/'results'/f'{label}_restoration.json',restored)
            if not all(x['restored'] for x in restored):raise RuntimeError('Mixer restoration needs attention')
def unity(card):
    for control,value in zip(CONTROLS,[','.join(['127']*16),'127',','.join(['on']*16),'on']):write_control(card,control,value)

def readback():
    with protected('readback') as card:
        (R/'results/mixer_before.txt').write_text(text(['amixer','-c',card,'contents']))
        (R/'results/stream_before.txt').write_text(Path(f'/proc/asound/card{card}/stream0').read_text())
        rows=[]
        for index in [0,1]:
            control=f'name=Mic Capture Volume,index={index}'
            for value in range(128):
                values=[127]*16 if index==0 else [127];values[0]=value
                start=time.monotonic();actual=write_control(card,control,','.join(map(str,values)))
                rows.append(dict(index=index,value=value,expected_db=value-127,actual=actual,
                                 exact=actual==','.join(map(str,values)),write_readback_ms=(time.monotonic()-start)*1000))
        boundaries=[]
        for value in ['128','255','-1']:
            start=time.monotonic();p=cmd(['amixer','-c',card,'cset','name=Mic Capture Volume,index=1',value])
            boundaries.append(dict(requested_raw=value,returncode=p.returncode,stderr=p.stderr,
                observed=read_control(card,'name=Mic Capture Volume,index=1')))
        p=cmd(['amixer','-c',card,'sset','Mic,1','6dB'])
        boundaries.append(dict(requested_db=6,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,
            observed=read_control(card,'name=Mic Capture Volume,index=1')))
        playback=[]
        for control in PLAYBACK:
            n=2 if 'index=0' in control else 1
            vals=['0','64','127'] if 'Volume' in control else ['off','on']
            for v in vals:
                wanted=','.join([v]*n);actual=write_control(card,control,wanted)
                playback.append(dict(control=control,wanted=wanted,actual=actual,match=wanted==actual))
        dump(R/'results/readback.json',dict(capture_levels=rows,boundary_requests=boundaries,playback_readback_only=playback))
        print('Readback',sum(x['exact'] for x in rows),'/',len(rows),flush=True)

def exact_params(card,rate,channels,fmt):
    lib=c.CDLL(ctypes.util.find_library('asound'));P=c.c_void_p
    def bind(name,args,ret=c.c_int):
        f=getattr(lib,name);f.argtypes=args;f.restype=ret;return f
    op=bind('snd_pcm_open',[c.POINTER(P),c.c_char_p,c.c_int,c.c_int]);close=bind('snd_pcm_close',[P])
    alloc=bind('snd_pcm_hw_params_malloc',[c.POINTER(P)]);free=bind('snd_pcm_hw_params_free',[P],None)
    any_=bind('snd_pcm_hw_params_any',[P,P]);h=P();pcm=P();steps=[]
    rc=op(c.byref(pcm),f'hw:{card},0'.encode(),1,1)
    if rc<0:return dict(accepted=False,steps=[dict(operation='open',returncode=rc)])
    try:
        alloc(c.byref(h));any_(pcm,h)
        specs=[('access','snd_pcm_hw_params_set_access',[c.c_int],[3]),
               ('format','snd_pcm_hw_params_set_format',[c.c_int],[fmt]),
               ('channels','snd_pcm_hw_params_set_channels',[c.c_uint],[channels]),
               ('rate','snd_pcm_hw_params_set_rate',[c.c_uint,c.c_int],[rate,0])]
        for name,fn,types,values in specs:
            rc=bind(fn,[P,P]+types)(pcm,h,*values);steps.append(dict(operation=name,returncode=rc))
            if rc<0:break
    finally:
        if h:free(h)
        close(pcm)
    return dict(accepted=all(s['returncode']>=0 for s in steps),steps=steps)

def rate_tests():
    with protected('formats') as card:
        unity(card);rows=[]
        plans=[(r,16,'S32_LE',10) for r in [8000,11025,12000,16000,22050,32000,44100,48000,96000]]
        plans += [(16000,ch,'S32_LE',10) for ch in [1,2,4,8]]
        plans += [(16000,16,'S16_LE',2),(16000,16,'S24_3LE',32)]
        for rate,channels,name,enum in plans:
            idle();row=dict(rate=rate,channels=channels,format=name,negotiation=exact_params(card,rate,channels,enum))
            if row['negotiation']['accepted']:
                output=R/'results'/f'capture_{rate}_{channels}_{name}.wav'
                if output.exists():raise RuntimeError('Refusing overwrite')
                p=subprocess.run(['arecord','-D',f'hw:{card},0','-t','wav','-r',str(rate),'-c',str(channels),'-f',name,
                    '-s',str(rate),'--fatal-errors','-v',str(output)],capture_output=True,text=True,timeout=5)
                row.update(returncode=p.returncode,stderr=p.stderr,raw=str(output))
                if p.returncode==0:
                    x,sr=sf.read(output,dtype='int32',always_2d=True)
                    row.update(frames=len(x),file_sample_rate=sr,stream=Path(f'/proc/asound/card{card}/stream0').read_text(),
                        zero_fraction_per_channel=np.mean(x==0,axis=0).tolist(),low_byte_zero_fraction=float(np.mean((x&255)==0)))
            rows.append(row)
        # Return shared audio clock to the research default by a bounded native capture.
        p=subprocess.run(['arecord','-D',f'hw:{card},0','-f','S32_LE','-r','16000','-c','16','-s','1600','-t','raw','/dev/null'],capture_output=True,text=True,timeout=3)
        dump(R/'results/formats.json',dict(rows=rows,restore_16k_returncode=p.returncode))
        print('Native supported captures',[r['rate'] for r in rows if r.get('returncode')==0],flush=True)

def live_gain():
    out=R/'results/live_gain';out.mkdir(exist_ok=False)
    # Repeat an identical low-volume 400 ms broadband burst once per second.
    fs=48000;rng=np.random.default_rng(160611)
    probe=signal.sosfilt(signal.butter(4,[700,4500],fs=fs,btype='bandpass',output='sos'),rng.normal(size=19200))
    probe=.06*probe/max(abs(probe))*signal.windows.tukey(len(probe),.2)
    specs=[]
    def add(name,vol=None,master=127,mute=None,master_on=True,duration=2):
        specs.append(dict(name=name,vol=[127]*16 if vol is None else vol,master=master,
            switches=['on']*16 if mute is None else ['off' if i in mute else 'on' for i in range(16)],master_on=master_on,duration=duration))
    add('baseline',duration=3)
    for db in [-1,-6,-12,-24,-48,-80,-127]:
        v=[127]*16;v[0]=127+db;add(f'ch1_{db}dB',v)
    add('ch1_restored')
    # Four simultaneous level assignments exercise every microphone independently.
    for group in range(4):
        v=[127 if i%4!=group else 115 for i in range(16)];add(f'group_{group}_minus12',v)
    add('all_restored')
    for db in [-6,-12,-24,-48,-80,-127]:add(f'master_{db}dB',master=127+db)
    add('master_restored')
    v=[127]*16;v[0]=115;add('ch1_minus12_master_minus6',v,121)
    add('channel1_mute',mute=[0]);add('master_mute',master_on=False);add('final_unity')
    end=3
    for s in specs:s['time']=end;end+=s['duration']
    fast_start=end+1;duration=fast_start+7
    y=np.zeros(round(duration*fs),np.float32)
    for sec in range(round(duration)):
        k=round((sec+.35)*fs)
        if k+len(probe)<=len(y):y[k:k+len(probe)]=probe
    # Continuous quiet probe during the 10 Hz gain-transition segment.
    k=round(fast_start*fs);n=round(4*fs)
    fast=signal.sosfilt(signal.butter(4,[700,4500],fs=fs,btype='bandpass',output='sos'),rng.normal(size=n))
    y[k:k+n]=.04*fast/max(abs(fast))
    sf.write(out/'stimulus.wav',np.column_stack([y,y]),fs,subtype='PCM_16')
    actual,_=sf.read(out/'stimulus.wav',dtype='float32');np.save(out/'probe16.npy',signal.resample_poly(actual[16800:36000,0],1,3))
    with protected('live_gain') as card:
        unity(card)
        # One known USB speaker only. Identify by physical path, not stale ALSA card.
        target='1-4.4.3.1.1.1';cards=[]
        for p in Path('/sys/class/sound').glob('card*'):
            if (p/'device').resolve().parent.name==target:cards.append(p.name[4:])
        assert len(cards)==1;speaker=cards[0]
        mix=text(['amixer','-c',speaker,'sget','PCM']);levels=[int(v) for v in re.findall(r'\[(\d+)%\]',mix)]
        if not levels or max(levels)>25:raise RuntimeError('Quiet test requires existing speaker volume <=25%; no increase performed')
        dump(out/'protocol.json',dict(specs=specs,duration_s=duration,fast_start=fast_start,speaker_path=target,speaker_card=speaker,
             speaker_mixer=mix,source_peak=.06,seed=160611,controls_changed='Capture only; playback mixer unchanged',
             acoustic_absolute_sensitivity='Not measured: no calibrated SPL reference'))
        rec=None;play=None;events=[];monitor=[];logs=[]
        try:
            log=(out/'arecord.log').open('w');logs.append(log)
            rec=subprocess.Popen(['arecord','-D',f'hw:{card},0','-t','wav','-r','16000','-c','16','-f','S32_LE',
                '--period-size=160','--buffer-size=1600','-s',str(round((duration+1)*16000)),'--fatal-errors','-v',str(out/'raw.wav')],stdout=subprocess.DEVNULL,stderr=log)
            status=Path(f'/proc/asound/card{card}/pcm0c/sub0/status');deadline=time.monotonic()+3
            while 'state: RUNNING' not in status.read_text():
                if rec.poll() is not None or time.monotonic()>deadline:raise RuntimeError('UMA capture did not start')
                time.sleep(.005)
            capture_status=status.read_text();capture_start=float(re.search(r'trigger_time:\s*([\d.]+)',capture_status).group(1))
            log=(out/'aplay.log').open('w');logs.append(log)
            play=subprocess.Popen(['aplay','-D',f'hw:{speaker},0','--fatal-errors','-v',str(out/'stimulus.wav')],stdout=subprocess.DEVNULL,stderr=log)
            epoch=time.monotonic()
            def wait(t):
                while time.monotonic()<epoch+t:
                    if rec.poll() is not None:raise RuntimeError('Capture stopped during gain changes')
                    time.sleep(min(.01,max(0,epoch+t-time.monotonic())))
            for s in specs:
                wait(s['time']);begin=time.monotonic()
                vals=[','.join(map(str,s['vol'])),str(s['master']),','.join(s['switches']),'on' if s['master_on'] else 'off']
                observed=[write_control(card,control,value) for control,value in zip(CONTROLS,vals)]
                events.append(dict(name=s['name'],target=s['time'],start=begin,end=time.monotonic(),values=observed))
                monitor.append(dict(time=time.monotonic(),capture=status.read_text()))
            wait(fast_start)
            for j in range(40):
                wait(fast_start+j*.1);v=[127]*16;v[0]=103 if j%2==0 else 127
                begin=time.monotonic();observed=write_control(card,CONTROLS[0],','.join(map(str,v)));finish=time.monotonic()
                events.append(dict(name='fast_gain',step=j,target=fast_start+j*.1,start=begin,end=finish,values=observed))
            write_control(card,CONTROLS[0],','.join(['127']*16))
            play_rc=play.wait(timeout=10);rec_rc=rec.wait(timeout=10)
            dump(out/'run.json',dict(epoch_monotonic=epoch,capture_trigger_monotonic=capture_start,
                capture_initial_status=capture_status,events=events,monitor=monitor,playback_returncode=play_rc,capture_returncode=rec_rc))
            print('Live capture complete',duration+1,'seconds',play_rc,rec_rc,flush=True)
        finally:
            for p in [play,rec]:
                if p is not None and p.poll() is None:p.terminate();p.wait(timeout=3)
            for f in logs:f.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['readback','formats','live']);a=ap.parse_args()
    {'readback':readback,'formats':rate_tests,'live':live_gain}[a.stage]()
