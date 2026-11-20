"""Controlled speech replay in the user's unchanged ten-output layout.

Digital source support and isolated-source VAD are retained separately. Probe
verification is necessary for inclusion; this is not a manual transcription,
an absolute SPL calibration, or a physical position survey.
"""
import argparse
import concurrent.futures
import importlib.util
import itertools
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
from .common import ROOT,LEGACY,SR,dump,sha,progress,model_output_length
from .empirical_playback_gate import MatchedCorrelation
from .hardware_recheck import mixer
from .models import AcousticModels
from .session_factorial import activity_schedule,smooth_mask,associate
from .metrics import diarization


def plan_cases(bank):
    plan=[]
    for rep in range(5):
        rng=np.random.default_rng(20261116+rep)
        selected=[str(bank[i]) for i in rng.choice(len(bank),10,replace=False)]
        devices=rng.permutation(10).tolist()
        for n in [4,8,10]:
            for k,overlap,sir in [(1,0.,None)]+list(itertools.product([2,3],[.2,.4,.6],[-5,0,5])):
                plan.append(dict(id=f'r{rep}_N{n}_K{k}_O{overlap}_SIR{sir}',repeat=rep,N=n,K=k,O=overlap,SIR=sir,
                    sources=selected[:n],devices=devices[:n]))
    return plan


def sources_for_case(case,cache,speech_peak=.04):
    if not .01<=speech_peak<=.2:raise ValueError('Speech peak must be between 0.01 and 0.2')
    masks,_=activity_schedule(case['N'],case['K'],case['O'],20261116+case['repeat'])
    taper=smooth_mask(masks);waves=[];references=[];shifts=[]
    for i,path in enumerate(case['sources']):
        dry,active=cache[path];support=masks[i]>.5;shift=0
        if not np.any(active&support):
            if not np.any(active):raise ValueError('Source contains no detected speech')
            shift=int(np.flatnonzero(support)[0]-np.flatnonzero(active)[0])
            dry=np.roll(dry,shift);active=np.roll(active,shift)
        active=active&support;shifts.append(shift);waves.append(dry*taper[i])
        edges=np.diff(np.r_[False,active,False].astype(int))
        for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            references.append(dict(speaker=str(i),device=case['devices'][i],start=a/SR,end=b/SR))
    gain=1.;measured=None
    if case['SIR'] is not None:
        overlap=(masks[0]>.5)&(masks.sum(0)>=2)
        target=waves[0];inter=sum(waves[1:]);ep=float(np.sum(target[overlap]**2));ip=float(np.sum(inter[overlap]**2))
        if min(ep,ip)<1e-12:raise ValueError('Empty digital SIR interval')
        gain=float(np.sqrt(ep*10**(-case['SIR']/10)/ip))
        waves=[waves[0],*[x*gain for x in waves[1:]]]
        measured=float(10*np.log10(ep/np.sum(sum(waves[1:])[overlap]**2)))
    scale=speech_peak/max(float(np.max(abs(x))) for x in waves)
    return [x*scale for x in waves],references,dict(circular_shifts_samples=shifts,digital_SIR_dB=measured,
        physical_received_SIR_dB=None,competing_gain=gain,common_scale=scale)


def probe_arrivals(template,observation,threshold):
    scores=MatchedCorrelation(observation,len(template))(template)
    times=np.array([1.,3.,27.,29.]);arrivals=[];quality=[]
    for t in times:
        a=round((t-.3)*SR);b=round((t+.8)*SR);at=a+int(np.argmax(scores[a:b]))
        arrivals.append(at/SR);quality.append(float(scores[at]))
    slope,offset=np.polyfit(times[:3],arrivals[:3],1)
    residual=np.asarray(arrivals)-(slope*times+offset)
    return dict(times=times.tolist(),arrivals=arrivals,quality=quality,threshold=threshold,
        clock_slope=float(slope),template_origin_offset=float(offset),residual_seconds=residual.tolist(),
        accepted=bool(min(quality)>threshold and max(abs(residual))<.004))


def capture(args):
    gate=Path(args.gate).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    result=json.loads((gate/'result.json').read_text())
    if result.get('all_ten_outputs_verified') is not True:
        dump(out/'completion.json',dict(status='blocked_failed_probe_gate',validated=False,
            reason='Ten-output arrival prerequisite failed. No speech trial is promoted to physical multi-speaker ground truth.'))
        return
    if (out/'protocol.json').exists():raise RuntimeError('Fresh capture directory required; preserve earlier attempt')
    speech_peak=getattr(args,'speech_peak',.04)
    if not .01<=speech_peak<=.2:raise ValueError('Speech peak must be between 0.01 and 0.2')
    gate_protocol=json.loads((gate/'protocol.json').read_text())
    plan=plan_cases(sorted((Path(args.prior)/'clean_identity/bank').resolve().glob('*.npz')))
    if args.limit:plan=plan[:args.limit]
    dump(out/'protocol.json',dict(cases=plan,expected=len(plan),layout='Unchanged user layout',
        speech_interval=[5.,25.],capture_seconds=33,probe_times=[1.,3.,27.,29.],
        amplitude=dict(speech_peak=speech_peak,probe_peak=gate_protocol['source_peak'],
            output_pcm_volume='25%',rule='Probe waveform copied exactly from the validated gate; speech uses a common peak cap after digital SIR setting; original controls restored'),
        source_reference='Known clean-source file identity plus automatic isolated-source Silero VAD intersected with exact digital support',
        alignment='Probe clock fit plus training-response peak on reference microphone; estimated dominant-path timing, not manual phonetic onset annotation',
        SIR='Digital source SIR only; room/microphone received SIR is not asserted from commanded gain',
        eligibility='All ten independently coded outputs must pass per-trial arrival and clock checks; valid 16-channel PCM and clean player exits required',
        dropout_limits='Codes bracket speech and recorder uses fatal error mode. These checks cannot prove every acoustic speech sample from each output was present.',
        validation_rule='Frozen prior gate NCC thresholds, all fit/held-out residuals <4 ms, no clipping, duplicate or all-zero channels',
        fail_stop='Stop capture after three consecutive ineligible trials; preserve all failures without threshold changes',
        no_geometry_or_human_transcript=True,gate_sha256=sha(gate/'result.json')))
    sys.path.insert(0,str(LEGACY/'src'));from motivation import hardware
    hardware.ROOT=out
    spec=importlib.util.spec_from_file_location('fixed_layout_player',ROOT.parents[1]/'play_10_speakers.py')
    player=importlib.util.module_from_spec(spec);spec.loader.exec_module(player)
    current=player.discover_speakers('UACDemo');original=json.loads((gate/'enumeration.json').read_text())
    # Resolve persistent USB bus paths, never assume today's ALSA card order.
    def key(s):return s['properties']['device.bus_path']
    mapping={key(s):s for s in current}
    if len(mapping)!=10 or any(key(s) not in mapping for s in original):raise RuntimeError('Output USB topology changed')
    sinks=[mapping[key(s)] for s in original];dump(out/'enumeration.json',sinks)
    filt=signal.butter(4,[300,6000],fs=SR,btype='bandpass',output='sos')
    sequential=json.loads((gate/'sequential_captures.json').read_text());templates=[];codes=[];delays=[]
    for i,c in enumerate(sequential):
        x,fs=sf.read(c['raw'],dtype='float32',always_2d=True)
        x=signal.sosfiltfilt(filt,x,axis=0);channels=result['rows'][i]['channels']
        templates.append(x[SR:round(2.8*SR),channels])
        stim,rate=sf.read(c['stimulus'],dtype='float32',always_2d=True)
        if fs!=SR or rate!=48000:raise ValueError('Probe sample rate mismatch')
        codes.append(stim[rate:round(1.8*rate),0])
        h=np.load(gate/f'device_{i:02d}_rir.npz')['responses'].mean(0)[:,0]
        delays.append(float(np.argmax(abs(h))/SR))
    models=AcousticModels(asr=False,embedding=False);cache={}
    for path in sorted({p for c in plan for p in c['sources']}):
        dry=np.load(path)['query'][:20*SR].astype(np.float32)
        dry/=max(float(np.sqrt(np.mean(dry**2))),1e-8);active=np.zeros(len(dry),bool)
        for span in models.vad(dry):active[round(span['start']*SR):round(span['end']*SR)]=True
        cache[path]=(dry,active)
    del models
    saved=[dict(card=s['properties']['alsa.card'],control=c,values=mixer(s['properties']['alsa.card'],c))
        for s in sinks for c in ['PCM Playback Volume','PCM Playback Switch']]
    dump(out/'mixer_backup.json',saved);old=os_signal.getsignal(os_signal.SIGTERM)
    def stop(signum,frame):raise InterruptedError('Restoring playback mixer controls')
    os_signal.signal(os_signal.SIGTERM,stop);records=[];consecutive_failures=0
    try:
        for s in sinks:subprocess.run(['amixer','-c',s['properties']['alsa.card'],'sset','PCM','25%','unmute'],capture_output=True,check=True)
        for case in plan:
            dest=out/case['id'];dest.mkdir(exist_ok=True)
            waves,reference,details=sources_for_case(case,cache,speech_peak);files=[]
            for i in range(10):
                wave=np.zeros(31*48000,np.float32)
                for at in [1.,3.,27.,29.]:wave[round(at*48000):round(at*48000)+len(codes[i])]=codes[i]
                if i in case['devices']:
                    speech=signal.resample_poly(waves[case['devices'].index(i)],3,1)
                    wave[5*48000:5*48000+len(speech)]=speech
                path=dest/f'playback_{i:02d}.wav';sf.write(path,np.column_stack([wave,wave]),48000,subtype='PCM_16');files.append(path)
            dump(dest/'case.json',dict(case=case,source_reference=reference,source_details=details,playback_sha256=[sha(p) for p in files]))
            barrier=threading.Barrier(10)
            def play(i):
                barrier.wait();start=time.monotonic()
                r=subprocess.run(['aplay','-D','hw:'+sinks[i]['properties']['alsa.card']+',0',str(files[i])],capture_output=True,text=True,timeout=45)
                return dict(returncode=r.returncode,stderr=r.stderr,start=start,end=time.monotonic())
            with concurrent.futures.ThreadPoolExecutor(10) as pool:
                jobs=[];raw=hardware.record(case['id'],33,lambda:jobs.extend(pool.submit(play,i) for i in range(10)))
                played=[j.result() for j in jobs]
            x,fs=sf.read(raw,dtype='float32',always_2d=True)
            if fs!=SR or x.shape[1]!=16:raise ValueError('Invalid capture shape')
            pcm_ok=bool(len(x)==33*SR and np.all(np.sqrt(np.mean(x*x,0))>1e-7) and np.max(abs(x))<.999
                and not any(np.array_equal(x[:,a],x[:,b]) for a in range(16) for b in range(a+1,16)))
            filtered=signal.sosfiltfilt(filt,x,axis=0);checks=[]
            for i in range(10):
                row=result['rows'][i]
                check=probe_arrivals(templates[i],filtered[:,row['channels']],row['simultaneous']['threshold'])
                check.update(device=i,training_response_peak_delay=delays[i]);checks.append(check)
            eligible=pcm_ok and all(c['accepted'] for c in checks) and all(p['returncode']==0 and 'underrun' not in p['stderr'].lower() for p in played)
            aligned=[]
            for r in reference:
                c=checks[r['device']]
                aligned.append(dict(r,start=(5+r['start'])*c['clock_slope']+c['template_origin_offset']+delays[r['device']]-5,
                    end=(5+r['end'])*c['clock_slope']+c['template_origin_offset']+delays[r['device']]-5))
            # Identical synchronous crop across all array channels; no per-channel alignment.
            sf.write(dest/'speech_array16.wav',x[5*SR:26*SR],SR,subtype='FLOAT')
            record=dict(id=case['id'],eligible=bool(eligible),raw=str(raw),raw_sha256=sha(raw),pcm_valid=pcm_ok,
                playback=played,probe_checks=checks,aligned_reference=aligned,evaluation_duration=21.,
                reference_status='Known clean source identities; automatic VAD and probe/response-based timing estimates')
            dump(dest/'capture.json',record);records.append(record)
            dump(out/'capture_progress.json',dict(expected=len(plan),recorded=len(records),eligible=sum(r['eligible'] for r in records)))
            progress('physical_speech_capture',case=case['id'],eligible=eligible)
            consecutive_failures=0 if eligible else consecutive_failures+1
            if consecutive_failures>=3:break
    finally:
        restored=[]
        for r in saved:
            try:restored.append(dict(r,restored=mixer(r['card'],r['control'],r['values'])==r['values']))
            except Exception as exc:restored.append(dict(r,restored=False,error=repr(exc)))
        dump(out/'mixer_restored.json',restored);os_signal.signal(os_signal.SIGTERM,old)
    if not all(r['restored'] for r in restored):raise RuntimeError('Mixer restoration failed')
    complete=len(records)==len(plan) and all(r['eligible'] for r in records)
    dump(out/'completion.json',dict(status='capture_completed' if complete else 'incomplete_capture_validation',
        expected=len(plan),recorded=len(records),eligible=sum(r['eligible'] for r in records),
        capture_validated=complete,validated=False,analysis_status='pending',geometry_verified=False,
        manually_annotated=False,reference_status='Known-source replay with automatic VAD/arrival reference'))


def analyze(args):
    out=Path(args.output);completion=json.loads((out/'completion.json').read_text())
    paths=sorted(out.glob('*/capture.json'))
    if not paths:return
    import torch
    from css.css import CssCfg,separate_and_stitch
    from css.helpers import load_css_model
    models=AcousticModels(asr=False,embedding=True)
    separator=load_css_model(ROOT/'models/css/css-models/notsofar/conformer1.0/mc')[0].eval()
    scored=0
    for p in paths:
        cap=json.loads(p.read_text());dest=p.parent
        if not cap['eligible']:continue
        if (dest/'result.json').exists():scored+=1;continue
        case=json.loads((dest/'case.json').read_text())['case']
        x,fs=sf.read(dest/'speech_array16.wav',dtype='float32',always_2d=True)
        if fs!=SR:raise ValueError('Unexpected speech capture rate')
        raw,cost=associate(models,[x[:,0]],case['N']);started=time.perf_counter()
        streams,_=separate_and_stitch(x[None,:,:7],separator,SR,torch.device('cuda'),CssCfg(show_progressbar=False))
        torch.cuda.synchronize();css_cost=time.perf_counter()-started
        original_lengths=[np.asarray(s).size for s in streams]
        separated=[model_output_length(np.asarray(s).ravel(),len(x)) for s in streams]
        pred,p_cost=associate(models,separated,case['N']);scores={}
        for name,hypotheses,seconds in [('raw',raw,cost),('P',pred,p_cost+css_cost)]:
            for knowledge,hyp in hypotheses.items():scores[name+'_'+knowledge]=dict(**diarization(cap['aligned_reference'],hyp,len(x)/SR),seconds=seconds,rtf=seconds/(len(x)/SR))
        dump(dest/'result.json',dict(case=case,conditions=scores,hypotheses=dict(raw=raw,P=pred),
            original_separator_samples=original_lengths,reference_status=cap['reference_status'],
            annotation_caveat='Automatic isolated-source VAD and estimated arrival; no human speech annotation or source position ground truth.'))
        scored+=1;progress('physical_speech_analysis',case=case['id'])
    completion.update(scored=scored,analysis_status='completed',validated=bool(completion.get('capture_validated') and scored==completion.get('expected')))
    if completion['validated']:completion['status']='completed'
    dump(out/'completion.json',completion)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['capture','analyze']);p.add_argument('--gate');p.add_argument('--prior');p.add_argument('--output',required=True);p.add_argument('--limit',type=int);p.add_argument('--speech-peak',type=float,default=.04)
    args=p.parse_args();capture(args) if args.mode=='capture' else analyze(args)
