"""Fresh playback gate using directly recorded, held-out probe templates.

The previous deconvolved-RIR templates had signal peaks comparable to null
peaks. This protocol removes that transfer-estimation step. Old captures and
failed decisions are preserved; this protocol is frozen before new capture.
"""
import argparse
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import signal as os_signal
import subprocess
import sys
import threading
import time
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.fft import rfft,irfft,next_fast_len
from .common import ROOT,LEGACY,SR,dump,progress,sha
from .hardware_recheck import mixer


class MatchedCorrelation:
    def __init__(self,observation,length):
        self.y=np.asarray(observation,float);self.length=length
        self.nfft=next_fast_len(len(self.y)+length-1)
        self.spectrum=rfft(self.y,self.nfft,axis=0)
        energy=np.r_[0.,np.cumsum(np.sum(self.y**2,axis=1))]
        self.window_energy=np.maximum(energy[length:]-energy[:-length],1e-20)
    def __call__(self,template):
        template=np.asarray(template,float)
        cross=np.sum(self.spectrum*rfft(template[::-1],self.nfft,axis=0),axis=1)
        correlation=irfft(cross,self.nfft)[self.length-1:len(self.y)]
        return abs(correlation)/np.sqrt(self.window_energy*max(float(np.sum(template**2)),1e-20))


def probe_waveform(index,peak=.06,family='noise',rate=48000):
    length=round(.8*rate)
    if family=='noise':
        rng=np.random.default_rng(202611160+index)
        code=signal.sosfilt(signal.butter(4,[600,5500],fs=rate,btype='bandpass',output='sos'),rng.normal(size=length))
    elif family=='phase_coded_chirp':
        # Independently seeded 64-chip sign sequences distinguish outputs.
        # Equal peak to the noise probe, greater RMS; no mixer-level increase.
        t=np.arange(length)/rate
        carrier=signal.chirp(t,f0=600,f1=5500,t1=.8,method='linear')
        chips=np.random.default_rng(202611180+index).choice([-1.,1.],64)
        code=carrier*chips[np.minimum((np.arange(length)*64/length).astype(int),63)]
    else:raise ValueError('Unknown probe family')
    return code/max(abs(code))*peak*signal.windows.tukey(length,.2)


def evaluate(template,observation,times,seed,controls=128):
    matcher=MatchedCorrelation(observation,len(template));score=matcher(template)
    windows=[(round((t-.3)*SR),round((t+.8)*SR)) for t in times]
    spectrum=rfft(template,axis=0);rng=np.random.default_rng(seed);null=[]
    for _ in range(controls):
        phase=rng.uniform(-np.pi,np.pi,len(spectrum));phase[0]=phase[-1]=0
        surrogate=irfft(spectrum*np.exp(1j*phase[:,None]),n=len(template),axis=0)
        cc=matcher(surrogate)
        null.append(max(float(np.max(cc[a:b])) for a,b in windows))
    threshold=1.1*max(null);arrivals=[];qualities=[]
    for a,b in windows:
        at=a+int(np.argmax(score[a:b]));arrivals.append(at/SR);qualities.append(float(score[at]))
    slope,offset=np.polyfit(times[:-1],arrivals[:-1],1) if len(times)>2 else (1.,arrivals[0]-times[0])
    residual=arrivals[-1]-(slope*times[-1]+offset)
    return dict(arrival_seconds=arrivals,normalized_multichannel_correlation=qualities,
        threshold=threshold,phase_randomized_null_maxima=null,
        heldout_timing_residual_seconds=float(residual),clock_drift_ppm=float((slope-1)*1e6),
        detected=bool(min(qualities)>threshold),stable_timing=bool(abs(residual)<.004))


def run(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise RuntimeError('Fresh output directory required; no overwrite of a prior gate')
    source_peak=getattr(args,'source_peak',.06)
    family=getattr(args,'probe_family','noise')
    leave_one_out=getattr(args,'leave_one_out',False)
    if not .01<=source_peak<=.2:raise ValueError('Probe peak must be between 0.01 and 0.2')
    protocol=dict(source_peak=source_peak,probe_family=family,leave_one_out=leave_one_out,output_pcm_volume='25%',source_rate=48000,capture_rate=SR,
        probe_seconds=.8,sequential_times=[1.,4.,7.],simultaneous_times=[2.,7.,12.,17.],
        template='First sequential probe, fixed [1,2.8] second capture interval; four highest training-template SNR channels',
        preprocessing='Fourth-order 300-6000 Hz bandpass, identical for training and held-out captures',
        threshold='1.1 times maximum searched-window NCC over 128 common-phase-randomized template controls; no absolute NCC floor',
        negative_control_scope='Empirical spectral surrogates, not a formally calibrated population false-alarm probability',
        positive_controls='Second and third sequential probe repetitions; third held out for timing',
        simultaneous_test='All ten distinct codes overlap in all four repetitions; first three fit clock, fourth validates',
        acceptance='Every device passes sequential and simultaneous detection/timing, PCM nonzero/nonduplicate/unclipped, playback exit 0 and no underruns',
        target_reason='Direct empirical templates remove noisy deconvolved-response prediction; fresh recording makes threshold choice independent of test outcomes',
        valid_ten_speaker_speech_ground_truth=False,physical_geometry_verified=False)
    if leave_one_out:
        protocol['additional_negative_control']='For each code, record the other nine outputs; threshold is also above 1.1 times the maximum code correlation in those four omitted-source windows. All other codes must be detectable in that recording using their spectral-control thresholds.'
    dump(out/'protocol.json',protocol)
    sys.path.insert(0,str(LEGACY/'src'));from motivation import hardware
    hardware.ROOT=out
    spec=importlib.util.spec_from_file_location('empirical_player',ROOT.parents[1]/'play_10_speakers.py')
    player=importlib.util.module_from_spec(spec);spec.loader.exec_module(player)
    sinks=player.discover_speakers('UACDemo');dump(out/'enumeration.json',sinks)
    if len(sinks)!=10:raise RuntimeError(f'Expected ten outputs, found {len(sinks)}')
    saved=[dict(card=s['properties']['alsa.card'],control=c,values=mixer(s['properties']['alsa.card'],c))
           for s in sinks for c in ['PCM Playback Volume','PCM Playback Switch']]
    dump(out/'mixer_backup.json',saved)
    old_handler=os_signal.getsignal(os_signal.SIGTERM)
    def terminate(signum,frame):raise InterruptedError('Terminated; restoring original mixer controls')
    os_signal.signal(os_signal.SIGTERM,terminate)
    def create_stimulus(i,times,seconds,name):
        rate=48000;code=probe_waveform(i,source_peak,family,rate)
        wave=np.zeros(seconds*rate,np.float32)
        for t in times:wave[round(t*rate):round(t*rate)+len(code)]=code
        path=out/f'{name}_{i:02d}.wav';sf.write(path,np.column_stack([wave,wave]),rate,subtype='PCM_16');return path
    def play(i,path):
        start=time.monotonic();r=subprocess.run(['aplay','-D','hw:'+sinks[i]['properties']['alsa.card']+',0',str(path)],capture_output=True,text=True,timeout=40)
        return dict(returncode=r.returncode,stderr=r.stderr,start_monotonic=start,end_monotonic=time.monotonic())
    seq=[];omitted=[]
    try:
        for s in sinks:subprocess.run(['amixer','-c',s['properties']['alsa.card'],'sset','PCM','25%','unmute'],check=True,capture_output=True)
        for i in range(10):
            stimulus=create_stimulus(i,[1.,4.,7.],9,'sequential')
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                jobs=[];raw=hardware.record(f'empirical_seq_{i:02d}',11,lambda:jobs.append(pool.submit(play,i,stimulus)))
                played=jobs[0].result()
            seq.append(dict(device_index=i,raw=str(raw),playback=played,stimulus=str(stimulus)))
            dump(out/'sequential_captures.json',seq);progress('empirical_gate_capture',device=i)
        stimuli=[create_stimulus(i,[2.,7.,12.,17.],20,'simultaneous') for i in range(10)]
        barrier=threading.Barrier(10)
        def together(i):barrier.wait();return play(i,stimuli[i])
        with concurrent.futures.ThreadPoolExecutor(10) as pool:
            jobs=[];raw=hardware.record('empirical_all_ten',23,lambda:jobs.extend(pool.submit(together,i) for i in range(10)))
            playback=[j.result() for j in jobs]
        dump(out/'simultaneous_capture.json',dict(raw=str(raw),playback=playback,raw_sha256=sha(raw)))
        if leave_one_out:
            for excluded in range(10):
                barrier=threading.Barrier(10)
                def without(i):
                    barrier.wait()
                    return dict(returncode=0,stderr='',excluded=True) if i==excluded else play(i,stimuli[i])
                with concurrent.futures.ThreadPoolExecutor(10) as pool:
                    jobs=[];negative=hardware.record(f'empirical_without_{excluded:02d}',23,lambda:jobs.extend(pool.submit(without,i) for i in range(10)))
                    neg_playback=[j.result() for j in jobs]
                omitted.append(dict(excluded=excluded,raw=str(negative),playback=neg_playback,raw_sha256=sha(negative)))
                dump(out/'omitted_captures.json',omitted);progress('empirical_gate_negative_capture',excluded=excluded)
    finally:
        restored=[]
        for r in saved:
            try:restored.append(dict(r,restored=mixer(r['card'],r['control'],r['values'])==r['values']))
            except Exception as e:restored.append(dict(r,restored=False,error=repr(e)))
        dump(out/'mixer_restored.json',restored);os_signal.signal(os_signal.SIGTERM,old_handler)
    if not all(r['restored'] for r in restored):raise RuntimeError('Playback mixer restoration failed')
    y,rate=sf.read(raw,dtype='float32',always_2d=True)
    if rate!=SR or y.shape[1]!=16:raise RuntimeError('Wrong UMA capture shape/rate')
    filt=signal.butter(4,[300,6000],fs=SR,btype='bandpass',output='sos')
    filtered=signal.sosfiltfilt(filt,y,axis=0);rows=[]
    duplicates=[[a,b] for a in range(16) for b in range(a+1,16) if np.array_equal(y[:,a],y[:,b])]
    pcm_valid=bool(np.all(np.sqrt(np.mean(y*y,0))>1e-7) and np.max(abs(y))<.999 and not duplicates)
    trained=[]
    for i,c in enumerate(seq):
        x,fs=sf.read(c['raw'],dtype='float32',always_2d=True)
        if fs!=SR or x.shape[1]!=16:raise RuntimeError('Wrong sequential capture shape/rate')
        x=signal.sosfiltfilt(filt,x,axis=0)
        train=x[SR:round(2.8*SR)]
        snr=np.mean(train**2,0)/np.maximum(np.mean(x[:round(.7*SR)]**2,0),1e-20)
        channels=np.argsort(snr)[-4:].tolist();template=train[:,channels]
        trained.append((template,channels))
        sequential=evaluate(template,x[:,channels],[4.,7.],2026111600+i)
        simultaneous=evaluate(template,filtered[:,channels],[2.,7.,12.,17.],2026111700+i)
        if leave_one_out:
            negative,neg_rate=sf.read(omitted[i]['raw'],dtype='float32',always_2d=True)
            if neg_rate!=SR or negative.shape[1]!=16:raise ValueError('Invalid omitted-source recording')
            negative=signal.sosfiltfilt(filt,negative,axis=0)
            cc=MatchedCorrelation(negative[:,channels],len(template))(template)
            absent_peak=max(float(np.max(cc[round((t-.3)*SR):round((t+.8)*SR)])) for t in [2.,7.,12.,17.])
            simultaneous.update(spectral_control_threshold=simultaneous['threshold'],omitted_source_maximum=absent_peak)
            simultaneous['threshold']=max(simultaneous['threshold'],1.1*absent_peak)
            simultaneous['detected']=min(simultaneous['normalized_multichannel_correlation'])>simultaneous['threshold']
        # Independent RIR estimate: train on repetitions 1/2, retain repeat 3
        # for prediction diagnostics. Keep the common playback delay in h.
        stimulus,source_rate=sf.read(c['stimulus'],dtype='float32',always_2d=True)
        dry=signal.resample_poly(stimulus[source_rate:round(1.8*source_rate),0],1,3)
        dry=signal.sosfiltfilt(filt,dry)
        nfft=next_fast_len(len(train)+len(dry));source_fft=rfft(dry,nfft)
        responses=[]
        for at in [1.,sequential['arrival_seconds'][0]]:
            captured=x[round(at*SR):round(at*SR)+len(train)]
            h=irfft(rfft(captured,nfft,axis=0)*source_fft[:,None].conj()/
                (abs(source_fft[:,None])**2+1e-4*np.max(abs(source_fft)**2)),nfft,axis=0)[:SR]
            responses.append(h.astype(np.float32))
        np.savez_compressed(out/f'device_{i:02d}_rir.npz',responses=np.stack(responses),sample_rate=SR)
        predicted=np.stack([signal.fftconvolve(dry,np.mean(responses,axis=0)[:,ch]) for ch in range(16)],axis=1)
        at=round(sequential['arrival_seconds'][1]*SR);held=x[at:at+len(predicted)]
        if len(held)!=len(predicted):raise RuntimeError('Incomplete held-out RIR response')
        coherence=np.sum(predicted*held,0)/np.sqrt(np.maximum(np.sum(predicted**2,0)*np.sum(held**2,0),1e-20))
        output_ok=all(p['returncode']==0 and 'underrun' not in p['stderr'].lower() for p in [c['playback'],playback[i]])
        accepted=pcm_valid and output_ok and all(v['detected'] and v['stable_timing'] for v in [sequential,simultaneous])
        rows.append(dict(device_index=i,channels=channels,sequential=sequential,simultaneous=simultaneous,accepted=accepted,
            rir_heldout_channel_cosine=coherence.tolist(),
            rir_note='Band-limited playback/room/capture response with shared USB delay retained; first two probes fit, third held out; detection pass does not guarantee high-quality RIR'))
        dump(out/'partial_results.json',rows);progress('empirical_gate_score',device=i,accepted=accepted)
    if leave_one_out:
        for item in omitted:
            negative,fs=sf.read(item['raw'],dtype='float32',always_2d=True)
            negative=signal.sosfiltfilt(filt,negative,axis=0);checks=[]
            for i,(template,channels) in enumerate(trained):
                if i==item['excluded']:continue
                cc=MatchedCorrelation(negative[:,channels],len(template))(template)
                peaks=[float(np.max(cc[round((t-.3)*SR):round((t+.8)*SR)])) for t in [2.,7.,12.,17.]]
                checks.append(dict(device=i,detected=min(peaks)>rows[i]['simultaneous']['spectral_control_threshold'],peaks=peaks))
            valid=all(c['detected'] for c in checks) and all(p['returncode']==0 and 'underrun' not in p['stderr'].lower() for p in item['playback'])
            rows[item['excluded']]['negative_recording_controls']=dict(valid=valid,present_sources=checks)
            rows[item['excluded']]['accepted']=rows[item['excluded']]['accepted'] and valid
    dump(out/'result.json',dict(status='completed',accepted=sum(r['accepted'] for r in rows),expected=10,
        all_ten_outputs_verified=all(r['accepted'] for r in rows),pcm_valid=pcm_valid,rows=rows,
        valid_10speaker_speech_ground_truth=False,physical_geometry_verified=False,
        note='Probe-arrival verification is separate from a physical speech experiment and an independent geometric survey.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--source-peak',type=float,default=.06);p.add_argument('--probe-family',choices=['noise','phase_coded_chirp'],default='noise');p.add_argument('--leave-one-out',action='store_true');run(p.parse_args())
