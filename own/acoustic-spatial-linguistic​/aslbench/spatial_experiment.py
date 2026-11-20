"""B2: measured-transfer synthetic mixtures, analytical and neural comparisons."""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
import torch
from .common import ROOT,SR,dump,append,progress,safe_id,model_output_length
from .metrics import sisdr,wer,quality,best_scored_stream
from .models import AcousticModels
from .gpu_cost import GpuCost

def leakage(ref,inter,estimate):
    if np.sum(np.asarray(estimate,dtype=np.float64)**2)<1e-12:return None
    basis=np.stack([ref,inter],axis=1).astype(np.float64)
    coefficients=np.linalg.lstsq(basis,np.asarray(estimate,np.float64),rcond=None)[0]
    target_power=np.sum((basis[:,0]*coefficients[0])**2)
    interference_power=np.sum((basis[:,1]*coefficients[1])**2)
    return float(10*np.log10((interference_power+1e-12)/(target_power+1e-12)))

def mvdr(x,inter,h,channels):
    x=x[:,channels];inter=inter[:,channels];h=h[:,channels]
    _,_,z=signal.stft(x,fs=SR,nperseg=512,noverlap=352,axis=0,boundary='zeros',padded=True)
    _,_,v=signal.stft(inter,fs=SR,nperseg=512,noverlap=352,axis=0,boundary='zeros',padded=True)
    # scipy layout is [frequency,microphone,time].
    R=np.einsum('fmt,fnt->fmn',v,v.conj())/v.shape[-1]
    R=R.astype(np.complex128)
    reg=np.maximum(np.trace(R,axis1=-2,axis2=-1).real/len(channels),1e-12)*1e-5
    R+=reg[:,None,None]*np.eye(len(channels))
    fft=1<<int(np.ceil(np.log2(max(len(h),512))));fft=max(fft,512)
    H=np.fft.rfft(h,n=fft,axis=0)[::fft//512]
    d=H/np.where(abs(H[:,:1])>1e-8,H[:,:1],1e-8)
    inv=np.linalg.solve(R,d[...,None])[...,0]
    den=np.einsum('fm,fm->f',d.conj(),inv)
    weights=inv/np.where(abs(den[:,None])>1e-12,den[:,None],1e-12)
    y=np.einsum('fm,fmt->ft',weights.conj(),z)
    _,y=signal.istft(y,fs=SR,nperseg=512,noverlap=352,boundary=True)
    return y[:len(x)].real.astype(np.float32)

def delay_sum(x,h,channels):
    # Calibration IR delay estimate; no assumed microphone geometry.
    from .spatial import gcc_phat
    out=np.zeros(len(x),np.float64)
    for m in channels:
        lag=gcc_phat(h[:,0],h[:,m],max_lag=64)[0]
        if lag<0:out[:lag]+=x[-lag:,m]
        elif lag>0:out[lag:]+=x[:-lag,m]
        else:out+=x[:,m]
    return (out/len(channels)).astype(np.float32)

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);hw=Path(args.hardware)
    gate=json.loads((hw/'sequential_summary.json').read_text())
    accepted={r['device_index'] for r in gate['rows'] if r['accepted']}
    if len(accepted)<3:
        raise RuntimeError('Fewer than three individually validated measured responses; cannot construct K=3 mixtures')
    irfiles=[p for p in sorted(hw.glob('device_*_rir.npz')) if int(p.name.split('_')[1]) in accepted]
    irs=[np.mean(np.load(p)['responses'][:2],axis=0) for p in irfiles]
    bank=sorted(Path(args.clean_bank).glob('bank/*.npz'))
    if len(bank)<15:raise RuntimeError('Insufficient disjoint clean speaker sources')
    dump(out/'protocol.json',dict(tier='measured-RIR synthetic; not simultaneous physical speech',
         target='reference-microphone source image, channel 0',K=[2,3],SIR=[-10,-5,0,5,10],
         imposed_overlap=[.2,.4,.6,.8],repeats=args.repeats,duration_seconds='full target utterance, 4-15 seconds',
         channels=[16,8,4,2],valid_response_files=[str(p) for p in irfiles],source_pairs='five seeded clean-speaker/physical-response pairings',
         oracle='MVDR uses measured target transfer and exact interfering source covariance',
         estimated='SC/MC Conformer neural masks; MC model supports exactly seven channels',
         angle_distance_movement='Not available without physical geometry/position measurements',
         S4='Conformer multichannel neural masking, not SpatialNet',
         S5='Same multichannel Conformer masks + MVDR',
         ablations=['duplicated mono 16ch','phase perturbation','magnitude only','mismatched transfer-to-channel mapping'],
         SI_SDR_metric='Best output stream is selected only during scoring, never during model inference'))
    dump(out/'length_policy.json',dict(policy='Right-zero-fill short convolution tails, preserve time zero and full reference duration',maximum_missing_samples=512))
    from css.css import CssCfg,separate_and_stitch
    from css.helpers import load_css_model
    mono=load_css_model(ROOT/'models/css/css-models/notsofar/conformer1.0/sc')[0].eval()
    multi=load_css_model(ROOT/'models/css/css-models/notsofar/conformer1.0/mc')[0].eval()
    asr=AcousticModels(asr=True,embedding=False)
    path=out/'trials.jsonl';done=set()
    if path.exists():done={json.loads(l)['id'] for l in path.read_text().splitlines()}
    for rep in range(args.repeats):
        rng=np.random.default_rng(20261116+rep)
        speech_paths=[bank[i] for i in rng.choice(len(bank),3,replace=False)]
        meta=json.loads(speech_paths[0].with_suffix('.json').read_text())
        candidates=[Path(p) for p in meta['source_files'][1]]
        if not any(4<=sf.info(p).duration<=15 for p in candidates):
            all_files=sorted((ROOT/'data/LibriSpeech/dev-clean'/speech_paths[0].stem).glob('*/*.flac'))
            candidates=all_files[len(all_files)//2:]
        target_path=next(p for p in candidates if 4<=sf.info(p).duration<=15)
        dry,fs=sf.read(target_path,dtype='float32');target_length=len(dry)
        source=[dry]+[np.load(p)['query'][:target_length].astype(np.float32) for p in speech_paths[1:]]
        transcript_file=next(target_path.parent.glob('*.trans.txt'))
        text_lookup=dict(line.split(' ',1) for line in transcript_file.read_text().splitlines())
        reference_text=text_lookup[target_path.stem]
        irindices=rng.choice(len(irs),3,replace=False);responses=[irs[i] for i in irindices]
        images=[np.stack([signal.fftconvolve(s,h[:,ch])[:len(s)] for ch in range(16)],axis=1).astype(np.float32)
                for s,h in zip(source,responses)]
        for k,sir,overlap in itertools.product([2,3],[-10,-5,0,5,10],[.2,.4,.6,.8]):
            target=images[0].copy();inter=sum(images[1:k]).copy();n=len(target);width=round(n*overlap);lo=(n-width)//2;hi=lo+width
            inter[:lo]=0;inter[hi:]=0
            inter*=np.sqrt(np.sum(target[lo:hi,0]**2)*10**(-sir/10)/max(np.sum(inter[:,0]**2),1e-20))
            gain=.2/max(float(np.max(abs(target+inter))),1e-12);target*=gain;inter*=gain;x=target+inter
            audio_dir=out/'audio'/f'{rep}_{k}_{sir}_{overlap}';audio_dir.mkdir(parents=True,exist_ok=True)
            sf.write(audio_dir/'reference.wav',target[:,0],SR,subtype='FLOAT')
            sf.write(audio_dir/'raw_mono.wav',x[:,0],SR,subtype='FLOAT')
            ref=target[:,0];baseline=sisdr(ref.copy(),x[:,0].copy())
            raw_id=f'{rep}:{k}:{sir}:{overlap}:S0'
            if raw_id not in done:
                tr=asr.transcribe(x[:,0]);append(path,dict(id=raw_id,repeat=rep,K=k,SIR=sir,imposed_overlap=overlap,
                    method='S0_reference_mic',variant='1ch',si_sdr=baseline,si_sdri=0.,baseline_si_sdr=baseline,
                    target_wer=wer(reference_text,tr['text']),asr=tr,seconds=tr['seconds'],oracle=False,
                    quality=quality(ref,x[:,0],SR),
                    target_source_file=str(target_path),reference_text=reference_text))
            variants={f'{nch}ch':(x,inter,responses[0],list(range(nch))) for nch in [16,8,4,2]}
            variants['duplicated_mono_16ch']=(np.repeat(x[:,:1],16,1),np.repeat(inter[:,:1],16,1),np.repeat(responses[0][:,:1],16,1),list(range(16)))
            permutation=np.roll(np.arange(16),3)
            variants['mismatched_transfer_mapping']=(x[:,permutation],inter[:,permutation],responses[0],list(range(16)))
            spectrum=np.fft.rfft(x,axis=0);phase=rng.uniform(-np.pi,np.pi,spectrum.shape);phase[:,0]=0;phase[0]=0;phase[-1]=0
            disturbed=np.fft.irfft(spectrum*np.exp(1j*phase),n=n,axis=0).astype(np.float32)
            variants['phase_perturbed']=(disturbed,inter,responses[0],list(range(16)))
            magnitude=np.fft.irfft(abs(spectrum)*np.exp(1j*np.angle(spectrum[:,:1])),n=n,axis=0).astype(np.float32)
            variants['magnitude_only']=(magnitude,inter,responses[0],list(range(16)))
            estimates={}
            for variant,(obs,noise,h,channels) in variants.items():
                for method in ['delay_sum','oracle_mvdr']:
                    tid=f'{rep}:{k}:{sir}:{overlap}:{variant}:{method}'
                    if tid in done:continue
                    t=time.perf_counter();y=delay_sum(obs,h,channels) if method=='delay_sum' else mvdr(obs,noise,h,channels)
                    value=sisdr(ref.copy(),y.copy());seconds=time.perf_counter()-t
                    artifact=audio_dir/(safe_id(variant+'_'+method)+'.wav');sf.write(artifact,y,SR,subtype='FLOAT')
                    tr=asr.transcribe(y)
                    append(path,dict(id=tid,repeat=rep,K=k,SIR=sir,imposed_overlap=overlap,variant=variant,method=method,
                        si_sdr=value,si_sdri=value-baseline if value is not None and baseline is not None else None,
                        si_sdr_undefined_reason='silent output' if value is None else None,
                        baseline_si_sdr=baseline,seconds=seconds,rtf=seconds/(n/SR),
                        target_wer=wer(reference_text,tr['text']),asr=tr,projection_leakage_db=leakage(ref,inter[:,0],y),
                        quality=quality(ref,y,SR),
                        target_source_file=str(target_path),reference_text=reference_text,
                        audio_artifact=str(artifact),
                        source_files=[str(p) for p in speech_paths],response_indices=irindices.tolist(),
                        oracle=True,steering_note='Unperturbed calibration response; deliberate mismatch for corruption controls'))
            for method,model,obs,cfg in [('S3_sc_css',mono,x[:,:1],CssCfg(show_progressbar=False)),
                ('S4_mc_mask',multi,x[:,:7],CssCfg(show_progressbar=False,mc_mvdr=False,mc_mask_floor_db=-np.inf)),
                ('S5_mc_mvdr',multi,x[:,:7],CssCfg(show_progressbar=False))]:
                tid=f'{rep}:{k}:{sir}:{overlap}:{method}'
                if tid in done:continue
                gpu_cost=GpuCost();t=time.perf_counter()
                streams,_=separate_and_stitch(obs[None],model,SR,torch.device('cuda'),cfg)
                torch.cuda.synchronize();seconds=time.perf_counter()-t
                measured_cost=gpu_cost.finish()
                original_lengths=[np.asarray(y).size for y in streams]
                streams=[model_output_length(y,n) for y in streams]
                scores=[sisdr(ref.copy(),np.asarray(y).ravel()[:n].copy()) for y in streams]
                best_index=best_scored_stream(scores);value=scores[best_index]
                best=np.asarray(streams[best_index]).ravel()[:n];tr=asr.transcribe(best)
                artifact=audio_dir/(method+'.wav');sf.write(artifact,best,SR,subtype='FLOAT')
                append(path,dict(id=tid,repeat=rep,K=k,SIR=sir,imposed_overlap=overlap,method=method,variant='1ch' if method=='S3_sc_css' else '7ch',
                    si_sdr=value,si_sdri=value-baseline if value is not None and baseline is not None else None,
                    si_sdr_undefined_reason='all output streams silent' if value is None else None,
                    baseline_si_sdr=baseline,seconds=seconds,
                    target_wer=wer(reference_text,tr['text']),asr=tr,projection_leakage_db=leakage(ref,inter[:,0],best),
                    quality=quality(ref,best,SR),
                    target_source_file=str(target_path),reference_text=reference_text,
                    audio_artifact=str(artifact),
                    original_output_samples=original_lengths,reference_samples=n,
                    measured_gpu_cost=measured_cost,
                    source_files=[str(p) for p in speech_paths],response_indices=irindices.tolist(),oracle=False,
                    stream_assignment='oracle best target stream for scoring only'))
        progress('B2_measured_rir',repeat=rep,event='done')
    records=[json.loads(line) for line in path.read_text().splitlines()]
    expected=args.repeats*2*5*4*20
    if len({r['id'] for r in records})!=expected:raise RuntimeError('Incomplete B2 condition grid')
    dump(out/'completion.json',dict(expected_trials=expected,completed_trials=len(records),status='completed',
        undefined_si_sdr_outputs=sum(r['si_sdr'] is None for r in records)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hardware',required=True);p.add_argument('--clean-bank',required=True)
    p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=5);run(p.parse_args())
