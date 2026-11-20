"""Continuous three-device fallback. Does not satisfy the ten-device physical gate."""
import argparse,concurrent.futures as cf,hashlib,json,subprocess,threading,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from hardware_validation import R,hw,discover,dump,peak

def validate_stream(path):
    sums=np.zeros(16);peaks=np.zeros(16);zeros=np.zeros(16,dtype=np.int64);clips=zeros.copy();low=zeros.copy();n=0
    hashes=[hashlib.sha256() for _ in range(16)]
    with sf.SoundFile(path) as f:
        sr=f.samplerate;channels=f.channels
        for z in f.blocks(blocksize=16000*10,dtype='int32',always_2d=True):
            y=z.astype(np.float64)/2**31;n+=len(z);sums+=(y*y).sum(0);peaks=np.maximum(peaks,abs(y).max(0))
            zeros+=(z==0).sum(0);clips+=(abs(y)>=.999).sum(0);low+=((z&255)==0).sum(0)
            for i,h in enumerate(hashes):h.update(z[:,i].tobytes())
    return dict(path=str(path),frames=n,channels=channels,sample_rate=sr,duration=n/sr,peak=peaks.tolist(),rms=np.sqrt(sums/n).tolist(),
        zero_fraction=(zeros/n).tolist(),clip_fraction=(clips/n).tolist(),low_byte_zero_fraction=(low/n).tolist(),
        identical_channel_pairs=[[i,j] for i in range(16) for j in range(i+1,16) if hashes[i].digest()==hashes[j].digest()],
        caveat='Frame count and ALSA logs do not prove absence of every USB-level dropped packet.')
hw.validate=validate_stream

def build(duration,label):
    folder=R/'data'/label;folder.mkdir(exist_ok=True)
    source=R/'data/fallback_3speaker';scene=json.loads((source/'scene.json').read_text())
    mapping=json.loads((source/'speaker_mapping.json').read_text());ds=[0,4,7]
    mask=np.zeros(int(duration*100)+1,bool)
    for u in scene['segments']:
        mask[max(0,int(u['start']*100)):min(len(mask),int(np.ceil(u['end']*100)))]=True
    marks=[2.,5.]
    # Probes occupy existing globally silent reference intervals, preserving the conversation clock.
    for target in np.arange(60,duration-30,120):
        choices=[t for t in np.arange(max(0,target-20),min(duration-.6,target+20),.1)
                 if not mask[max(0,int((t-.1)*100)):int((t+.5)*100)].any()]
        if choices:marks.append(10+min(choices,key=lambda t:abs(t-target)))
    marks.extend([duration+12,duration+15]);length=duration+20
    probes=np.load(R/'data/calibration/templates.npz')['probes'];rows=[]
    for j,d in enumerate(ds):
        x,sr=sf.read(source/f'speaker_{j:02}.wav',frames=int(duration*16000),dtype='float32')
        energy=x[abs(x)>1e-5];rms=np.sqrt(np.mean(energy**2));gain=min(.025/(rms+1e-12),.20/(max(abs(x))+1e-12))
        speech=signal.resample_poly(x,3,1)*gain;y=np.zeros(int(length*48000),np.float32)
        y[480000:480000+len(speech)]=speech
        probe=signal.resample_poly(probes[d],3,1).astype(np.float32)
        for t in marks:
            a=round(t*48000);y[a:a+len(probe)]+=probe
        p=folder/f'device_{d:02}.wav'
        with sf.SoundFile(p,'w',samplerate=48000,channels=2,subtype='PCM_16') as f:
            for a in range(0,len(y),480000):f.write(np.repeat(y[a:a+480000,None],2,axis=1))
        rows.append(dict(device=d,speaker=mapping[j]['speaker_id'],source=str(source/f'speaker_{j:02}.wav'),playback=str(p),digital_gain=float(gain),peak=float(max(abs(y)))))
    protocol=dict(label=label,duration=duration,total_playback_s=length,recording_s=length+4,conversation_offset_s=10,devices=ds,rows=rows,
        markers_s=marks,source_scene=scene,source_status='three real voices, annotation-gated headset tracks with leakage; Bmr001 source notes document channel synchronization issues',
        physical_ten_speaker=False,capture_rate=16000,playback_rate=48000)
    dump(folder/'protocol.json',protocol);return protocol

def run(protocol):
    label=protocol['label'];dest=R/f'results/{label}.json'
    if dest.exists():raise RuntimeError(f'Refusing to overwrite {dest}')
    sinks=discover();pool=cf.ThreadPoolExecutor(4);jobs=[];anchor=[];barrier=threading.Barrier(3);stop=threading.Event();monitor=[]
    def watch():
        while not stop.wait(15):
            row=dict(time_s=time.perf_counter()-anchor[0],streams={})
            for d in protocol['devices']:
                card=sinks[d]['properties']['alsa.card']
                for p in [Path(f'/proc/asound/card{card}/pcm0p/sub0/status'),Path(f'/proc/asound/card{card}/stream0')]:
                    try:row['streams'][str(p)]=p.read_text()
                    except OSError as e:row['streams'][str(p)]=str(e)
            monitor.append(row);dump(R/f'results/hardware/{label}_monitor.json',monitor)
    def play(row):
        d=row['device'];cmd=['aplay','-D',f'hw:{sinks[d]["properties"]["alsa.card"]},0','--disable-resample','--disable-format','--disable-channels','--disable-softvol','--fatal-errors','-v',row['playback']]
        barrier.wait();start=time.perf_counter();p=subprocess.run(cmd,capture_output=True,text=True,timeout=protocol['total_playback_s']+30)
        return dict(device=d,speaker=row['speaker'],host_start=start-anchor[0],elapsed=time.perf_counter()-start,returncode=p.returncode,stderr=p.stderr,command=cmd)
    def begin():
        anchor.append(time.perf_counter());jobs.extend(pool.submit(play,r) for r in protocol['rows']);pool.submit(watch)
    started=time.time()
    try:raw=hw.record(label,protocol['recording_s'],begin);timings=[j.result() for j in jobs]
    finally:stop.set();pool.shutdown(wait=True)
    probes=np.load(R/'data/calibration/templates.npz')['probes'];alignment=[]
    for tm in timings:
        d=tm['device'];marks=[]
        for t in protocol['markers_s']:
            # Limited disk windows avoid loading the long 16-channel waveform for each probe.
            lo=max(0,int((t+tm['host_start']-.2)*16000));hi=lo+32000
            x,sr=sf.read(raw,start=lo,stop=hi,dtype='float32',always_2d=True)
            v=peak(x,probes[d],t+tm['host_start']-lo/16000);v['time']+=lo/16000;marks.append(v)
        expected=np.array(protocol['markers_s']);observed=np.array([v['time'] for v in marks]);scores=np.array([v['ncc'] for v in marks])
        detected=scores>.15;train=detected & (np.arange(len(marks))%2==0);hold=detected & ~train
        slope,intercept=np.polyfit(expected[train],observed[train],1);res=observed-(slope*expected+intercept)
        valid=bool(detected.all() and train.sum()>=2 and hold.sum()>=1 and max(abs(res[hold]))<.004 and tm['returncode']==0)
        alignment.append(dict(device=d,speaker=tm['speaker'],markers=marks,expected=expected.tolist(),detected=detected.tolist(),slope=float(slope),
            offset_s=float(intercept),relative_drift_ppm=float((slope-1)*1e6),residual_ms=(res*1000).tolist(),holdout=hold.tolist(),valid=valid))
    result=dict(protocol=protocol,raw=str(raw),timings=timings,alignment=alignment,valid=all(r['valid'] for r in alignment),wall_seconds=time.time()-started)
    dump(dest,result);print('RECORDING_RESULT',label,result['valid'],[(r['device'],r['relative_drift_ppm']) for r in alignment],flush=True)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['prepare','pilot','full'],required=True);p.add_argument('--suffix',default='');a=p.parse_args()
    if a.mode=='prepare':
        build(180,'pilot_three');build(2180,'continuous_three');return
    gate=json.loads((R/'results/hardware/scale_03.json').read_text())
    assert [r['device'] for r in gate['rows'] if r['code_valid']]==[0,4,7]
    if a.mode=='full':assert json.loads((R/f'results/pilot_three{a.suffix}.json').read_text())['valid']
    label=('pilot_three' if a.mode=='pilot' else 'continuous_three')+a.suffix
    run(json.loads((R/f'data/{label}/protocol.json').read_text()))

if __name__=='__main__':main()
