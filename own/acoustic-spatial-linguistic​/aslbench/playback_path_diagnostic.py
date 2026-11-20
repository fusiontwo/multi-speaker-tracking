"""Bounded playback-path diagnosis; this never grants speech-capture eligibility."""
import argparse
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import signal as os_signal
import subprocess
import sys
import time
import numpy as np
import soundfile as sf
from scipy import signal
from .common import ROOT, LEGACY, SR, dump, sha, progress
from .hardware_recheck import mixer
from .empirical_playback_gate import MatchedCorrelation


def command(args):
    return subprocess.check_output(args, text=True, timeout=15).strip()


def run(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise RuntimeError('Use a fresh diagnostic directory')
    spec=importlib.util.spec_from_file_location('player',ROOT.parents[1]/'play_10_speakers.py')
    player=importlib.util.module_from_spec(spec);spec.loader.exec_module(player)
    sinks=player.discover_speakers('UACDemo')
    if len(sinks)!=10:raise RuntimeError('Expected the ten existing output devices')
    indices=[int(i) for i in args.indices.split(',')]
    sys.path.insert(0,str(LEGACY/'src'));from motivation import hardware
    hardware.ROOT=out
    dump(out/'enumeration.json',sinks)
    saved=[]
    for i in indices:
        s=sinks[i];card=s['properties']['alsa.card']
        saved.append(dict(index=i,name=s['name'],card=card,mute=s['mute'],
            pulse_volumes=[str(v['value']) for v in s['volume'].values()],
            controls={c:mixer(card,c) for c in ['PCM Playback Volume','PCM Playback Switch']}))
    dump(out/'mixer_backup.json',saved)
    dump(out/'protocol.json',dict(indices=indices,backends=['alsa','pulse'],layout_changed=False,
        pulses_seconds=[1,4,7],pulse_peaks=[.03,.06,.12],pulse_duration=.6,
        waveform='500-5500 Hz logarithmic sweep with Tukey envelope',output_setting='25%',
        acceptance='Diagnostic only. No thresholds are revised and no physical speech ground truth is admitted.',
        purpose='Separate failure of broadband-noise matching from output/backend/capture failure'))
    rate=48000;t=np.arange(round(.6*rate))/rate
    sweep=signal.chirp(t,500,.6,5500,method='logarithmic')*signal.windows.tukey(len(t),.2)
    wave=np.zeros(9*rate,np.float32)
    for at,peak in zip([1,4,7],[.03,.06,.12]):wave[at*rate:at*rate+len(t)]=sweep*peak
    stimulus=out/'stimulus.wav';sf.write(stimulus,np.column_stack([wave,wave]),rate,subtype='PCM_16')
    rows=[];old=os_signal.getsignal(os_signal.SIGTERM)
    def stop(signum,frame):raise InterruptedError('Restore playback controls on termination')
    os_signal.signal(os_signal.SIGTERM,stop)
    try:
        for i in indices:
            s=sinks[i];card=s['properties']['alsa.card']
            for backend in ['alsa','pulse']:
                if backend=='pulse':
                    command(['pactl','set-sink-volume',s['name'],'25%'])
                    command(['pactl','set-sink-mute',s['name'],'0'])
                else:command(['amixer','-c',card,'sset','PCM','25%','unmute'])
                before={c:mixer(card,c) for c in saved[0]['controls']}
                argv=(['aplay','-D','hw:'+card+',0',str(stimulus)] if backend=='alsa' else
                    ['paplay','--device='+s['name'],'--volume=65536',
                     '--property=node.dont-fallback=true','--property=node.dont-reconnect=true',str(stimulus)])
                def play():
                    start=time.monotonic();p=subprocess.run(argv,capture_output=True,text=True,timeout=20)
                    return dict(command=argv,returncode=p.returncode,stderr=p.stderr,start=start,end=time.monotonic())
                with concurrent.futures.ThreadPoolExecutor(1) as pool:
                    futures=[];raw=hardware.record(f'diagnostic_{i:02d}_{backend}',11,lambda:futures.append(pool.submit(play)))
                    played=futures[0].result()
                x,fs=sf.read(raw,dtype='float32',always_2d=True)
                if fs!=SR or x.shape[1]!=16:raise RuntimeError('Unexpected capture format')
                filt=signal.butter(4,[450,6000],fs=SR,btype='bandpass',output='sos')
                y=signal.sosfiltfilt(filt,x,axis=0)
                template=signal.sosfiltfilt(filt,signal.resample_poly(sweep,1,3))
                scores=np.stack([MatchedCorrelation(y[:,ch:ch+1],len(template))(template[:,None]) for ch in range(16)],1)
                background=np.mean(y[round(.3*SR):round(.8*SR)]**2,axis=0)
                probes=[]
                for at in [1,4,7]:
                    lo,hi=round((at-.3)*SR),round((at+1.2)*SR)
                    sample,ch=np.unravel_index(np.argmax(scores[lo:hi]),scores[lo:hi].shape);arrival=(lo+sample)/SR
                    energy=np.mean(y[lo+sample:lo+sample+len(template)]**2,axis=0)
                    probes.append(dict(scheduled=at,peak_arrival=arrival,best_channel=int(ch),
                        matched_correlation=float(scores[lo+sample,ch]),
                        band_energy_vs_background_db=(10*np.log10(np.maximum(energy,1e-20)/np.maximum(background,1e-20))).tolist()))
                row=dict(device_index=i,bus_path=s['properties']['device.bus_path'],backend=backend,raw=str(raw),
                    raw_sha256=sha(raw),playback=played,mixer_before=before,
                    mixer_after={c:mixer(card,c) for c in before},probes=probes,
                    diagnostic_only=True,peak=float(np.max(abs(x))))
                rows.append(row);dump(out/'results.json',rows)
                progress('playback_path_diagnostic',device=i,backend=backend,
                    correlations=[round(p['matched_correlation'],4) for p in probes])
    finally:
        restored=[]
        for s in saved:
            errors=[]
            try:
                command(['pactl','set-sink-volume',s['name'],*s['pulse_volumes']])
                command(['pactl','set-sink-mute',s['name'],'1' if s['mute'] else '0'])
                for c,v in s['controls'].items():
                    if mixer(s['card'],c,v)!=v:errors.append(c)
            except Exception as e:errors.append(repr(e))
            restored.append(dict(device_index=s['index'],restored=not errors,errors=errors))
        dump(out/'mixer_restored.json',restored);os_signal.signal(os_signal.SIGTERM,old)
    if not all(r['restored'] for r in restored):raise RuntimeError('Mixer restoration failed')
    dump(out/'completion.json',dict(status='completed',captures=len(rows),validates_speech_capture=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--indices',default='0,5,9')
    run(p.parse_args())
