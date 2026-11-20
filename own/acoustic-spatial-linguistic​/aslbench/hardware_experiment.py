"""Output-arrival gate and sequential measured transfer functions; no assumed azimuths."""
import argparse
import concurrent.futures
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from .common import ROOT,LEGACY,SR,dump,progress
from .spatial import extract,gcc_phat

def overlapping_gate(hardware,sinks,out,peak=.03):
    """Identify all ten independent probes while every output carries sound."""
    sr=48000;seconds=42;times=[3.,13.,23.,33.];templates=[];files=[]
    for i in range(10):
        rng=np.random.default_rng(20261116+i)
        code=signal.sosfilt(signal.butter(4,[600,5500],fs=sr,btype='bandpass',output='sos'),rng.normal(size=sr//2))
        code=(code/max(abs(code))*peak*signal.windows.tukey(len(code),.2)).astype(np.float32)
        x=np.zeros(sr*seconds,np.float32)
        for t in times:x[round(t*sr):round(t*sr)+len(code)]=code
        path=out/f'overlap_code_{i:02d}.wav';sf.write(path,np.column_stack([x,x]),sr,subtype='PCM_16');files.append(path)
        templates.append(signal.resample_poly(code,1,3))
    pool=concurrent.futures.ThreadPoolExecutor(10);barrier=threading.Barrier(10);jobs=[]
    def play(i):
        barrier.wait();start=time.monotonic()
        p=subprocess.run(['aplay','-D',f'hw:{sinks[i]["properties"]["alsa.card"]},0',str(files[i])],capture_output=True,text=True,timeout=seconds+15)
        return dict(start=start,end=time.monotonic(),returncode=p.returncode,stderr=p.stderr)
    try:
        raw=hardware.record('fully_overlapping_codes',seconds+4,lambda:jobs.extend(pool.submit(play,i) for i in range(10)))
        playback=[j.result() for j in jobs]
    finally:pool.shutdown(wait=True)
    x,fs=sf.read(raw,dtype='float32',always_2d=True);rows=[]
    for i,template in enumerate(templates):
        ccs=[]
        for ch in range(16):
            corr=abs(signal.fftconvolve(x[:,ch],template[::-1],mode='valid'))
            energy=signal.fftconvolve(x[:,ch]**2,np.ones(len(template)),mode='valid')
            ccs.append(corr/np.sqrt(np.maximum(energy,1e-20)*np.sum(template**2)))
        cc=np.max(ccs,axis=0);null=cc[:2*fs];threshold=max(.10,float(np.quantile(null,.999))*5)
        arrivals=[];qualities=[]
        for t in times:
            lo=round(t*fs);hi=min(len(cc),round((t+2)*fs));at=lo+int(np.argmax(cc[lo:hi]))
            arrivals.append(at/fs);qualities.append(float(cc[at]))
        slope,offset=np.polyfit(times[:3],arrivals[:3],1);residual=float(arrivals[3]-(slope*times[3]+offset))
        rows.append(dict(device_index=i,arrival_seconds=arrivals,normalized_correlation=qualities,
            threshold=threshold,null_99_9_percentile=float(np.quantile(null,.999)),clock_drift_ppm=float((slope-1)*1e6),
            heldout_timing_residual_seconds=residual,playback=playback[i],
            accepted=bool(min(qualities)>threshold and abs(residual)<.004 and playback[i]['returncode']==0)))
    dump(out/'overlapping_gate.json',dict(raw=str(raw),rows=rows,all_ten_code_arrivals=all(r['accepted'] for r in rows),
        threshold_rule='max(0.10, 5 x 99.9th-percentile silence-window NCC); first 3 timing points fit, fourth held out',
        scope='Ten distinct 0.5-second band-limited probes overlap in every repetition; not a speech recognition experiment'))
    return rows

def run(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(LEGACY/'src'))
    from motivation import hardware
    hardware.ROOT=out
    spec=importlib.util.spec_from_file_location('existing_player',ROOT.parents[1]/'play_10_speakers.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    sinks=mod.discover_speakers('UACDemo');dump(out/'enumeration.json',sinks)
    if len(sinks)!=10:raise RuntimeError(f'Expected 10 output devices, found {len(sinks)}')
    source_peak=getattr(args,'source_peak',.06)
    dump(out/'protocol.json',dict(source_peak=source_peak,source_rate=48000,capture_rate=SR,
        capture_channels=16,repetitions=3,stimulus='log chirp 300-6500 Hz, 2 seconds',
        geometry_status='unmeasured channel coordinates and USB-to-angle mapping',
        doa_error=None,doa_reason='No calibrated physical coordinates or azimuth reference',
        rir_definition='Band-limited measured loudspeaker-room-microphone transfer response; common absolute delay replaced by 128-sample guard so earlier channels are not circularly discarded',
        absolute_spl=None,physical_distance_sweep='cannot move speakers remotely',
        safeguards=getattr(args,'mixer_note','Original capture mixer restored in finally; output mixer unchanged')))
    sr=48000;t=np.arange(2*sr)/sr
    probe=(source_peak*signal.chirp(t,300,2,6500,method='logarithmic')*signal.windows.tukey(len(t),.1)).astype(np.float32)
    stimulus=np.zeros(11*sr,np.float32)
    for start in [1.,4.,7.]:stimulus[round(start*sr):round(start*sr)+len(probe)]=probe
    path=out/'sequential_sweep.wav';sf.write(path,np.column_stack([stimulus,stimulus]),sr,subtype='PCM_16')
    template=signal.resample_poly(probe,1,3);rows=[]
    for i,sink in enumerate(sinks):
        meta=out/f'device_{i:02d}.json'
        if meta.exists():rows.append(json.loads(meta.read_text()));continue
        pool=concurrent.futures.ThreadPoolExecutor(1);jobs=[]
        def play():
            start=time.monotonic()
            result=subprocess.run(['aplay','-D',f'hw:{sink["properties"]["alsa.card"]},0',str(path)],
                                   capture_output=True,text=True,timeout=18)
            return dict(start=start,end=time.monotonic(),returncode=result.returncode,stderr=result.stderr)
        try:
            raw=hardware.record(f'sweep_device_{i:02d}',15,lambda:jobs.append(pool.submit(play)))
            playback=jobs[0].result()
        finally:pool.shutdown(wait=True)
        x,fs=sf.read(raw,dtype='float32',always_2d=True);ccs=[]
        if fs!=SR or x.shape[1]!=16:raise RuntimeError('Expected synchronized 16-channel, 16-kHz UMA capture')
        for ch in range(16):
            corr=abs(signal.fftconvolve(x[:,ch],template[::-1],mode='valid'))
            energy=signal.fftconvolve(x[:,ch]**2,np.ones(len(template)),mode='valid')
            ccs.append(corr/np.sqrt(np.maximum(energy,1e-20)*np.sum(template**2)))
        cc=np.max(ccs,axis=0);arrival=[];qualities=[];responses=[]
        for expected in [1.,4.,7.]:
            lo=round(expected*fs);hi=min(len(cc),round((expected+2.)*fs))
            idx=lo+int(np.argmax(cc[lo:hi]));arrival.append(idx/fs);qualities.append(float(cc[idx]))
            # One alignment shift shared by all channels preserves relative delay.
            a=max(0,idx-128);segment=x[a:a+len(template)+SR]
            nfft=1<<int(np.ceil(np.log2(len(segment)+len(template))))
            # Retain the shared 128-sample guard in h. Subtracting it here would
            # wrap earlier microphone arrivals to the discarded FFT tail.
            S=np.fft.rfft(template,nfft)
            Y=np.fft.rfft(segment,nfft,axis=0);reg=1e-4*np.max(abs(S)**2)
            h=np.fft.irfft(Y*S[:,None].conj()/(abs(S[:,None])**2+reg),nfft,axis=0)[:SR]
            responses.append(h.astype(np.float32))
        arr=np.array(arrival);slope,offset=np.polyfit([1,4],arr[:2],1)
        residual=float(arr[2]-(slope*7+offset))
        channel_rms=np.sqrt(np.mean(x*x,axis=0));clipping=np.mean(abs(x)>=.999,axis=0)
        duplicate_channels=[[a,b] for a in range(16) for b in range(a+1,16) if np.array_equal(x[:,a],x[:,b])]
        channels_valid=bool(np.all(channel_rms>1e-7) and np.max(clipping)<.001 and not duplicate_channels)
        valid=bool(min(qualities)>.15 and abs(residual)<.004 and playback['returncode']==0 and channels_valid)
        np.savez_compressed(out/f'device_{i:02d}_rir.npz',responses=np.stack(responses),sample_rate=fs)
        region=x[round(arrival[0]*fs):round((arrival[0]+2)*fs)]
        lag=[gcc_phat(region[:,0],region[:,ch],max_lag=64)[0] for ch in range(1,16)]
        z=extract(region)
        np.savez_compressed(out/f'device_{i:02d}_features.npz',features=z['features'],scm=z['scm'],
                            frequency=z['freq'],frame_times=z['times'])
        row=dict(device_index=i,usb_device=sink,raw=str(raw),arrival_seconds=arrival,
            normalized_correlation=qualities,clock_drift_ppm=float((slope-1)*1e6),
            heldout_timing_residual_seconds=residual,accepted=valid,playback=playback,
            rms=channel_rms.tolist(),peak=np.max(abs(x),axis=0).tolist(),
            clipping_fraction=clipping.tolist(),tdoa_ref0_samples=lag,channels_valid=channels_valid,identical_channel_pairs=duplicate_channels,
            physical_azimuth=None,physical_distance=None)
        dump(meta,row);rows.append(row);progress('hardware',device=i,accepted=valid)
    dump(out/'sequential_summary.json',dict(n_devices=len(rows),accepted=sum(r['accepted'] for r in rows),
         measured_rir_synthetic_eligible=all(r['accepted'] for r in rows),rows=rows))
    hardware.calibration(seconds=65,backend='alsa')
    gate=json.loads((out/'results/audit/playback_calibration_alsa.json').read_text())
    simultaneous=overlapping_gate(hardware,sinks,out,getattr(args,'overlap_peak',.03))
    dump(out/'physical_gate.json',dict(continuous_streams_accepted=sum(r['accepted'] for r in gate['results']),
         simultaneous_probe_outputs_accepted=sum(r['accepted'] for r in simultaneous),expected=10,
         all_ten_outputs_verified=all(r['accepted'] for r in gate['results']) and all(r['accepted'] for r in simultaneous),
         valid_10speaker_ground_truth=False,reason='Output-arrival calibration only; no physical ten-speaker speech trial or calibrated geometry',
         geometry_verified=False,sources=['results/audit/playback_calibration_alsa.json','overlapping_gate.json']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args())
