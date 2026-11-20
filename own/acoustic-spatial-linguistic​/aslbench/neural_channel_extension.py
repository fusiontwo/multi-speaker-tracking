"""Shared mono neural encoder, cross-microphone mask consensus, variable-M MVDR.

Every microphone is processed by the identical pretrained network. Mask output
permutations are aligned using only observed masks, then averaged. This is an
explicit array-size-independent extension, not a 16-channel SpatialNet model.
"""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.optimize import linear_sum_assignment
import torch
from .common import ROOT,SR,dump,append,sha,model_output_length,progress
from .metrics import sisdr,quality,wer,best_scored_stream
from .models import AcousticModels
from .spatial_experiment import leakage
from .gpu_cost import GpuCost


def align_masks(reference,other):
    cost=np.mean(abs(reference[..., :,None]-other[...,None,:]),axis=(0,1))
    i,j=linear_sum_assignment(cost)
    return other[...,j[np.argsort(i)]]


def mask_mvdr(z,masks):
    # z [F,T,M], masks [F,T,S]. Soft covariance estimates, same loading for all M.
    channels=z.shape[-1];noise=np.maximum(1.-np.max(masks,axis=-1,keepdims=True),1e-6)
    all_masks=np.concatenate([masks,noise],axis=-1)
    scm=np.einsum('fts,ftm,ftn->sfmn',all_masks,z,z.conj()).astype(np.complex128)
    scm/=np.maximum(all_masks.sum(axis=1).T[...,None,None],1e-8)
    result=[]
    for s in range(masks.shape[-1]):
        other=scm[np.arange(len(scm))!=s].sum(0)
        scale=np.maximum(np.trace(other,axis1=-2,axis2=-1).real/channels,1e-12)
        other+=1e-6*scale[:,None,None]*np.eye(channels)
        product=np.linalg.solve(other,scm[s]);den=np.trace(product,axis1=-2,axis2=-1)
        weights=np.divide(product[:,:,0],den[:,None],out=np.zeros_like(product[:,:,0]),where=abs(den[:,None])>1e-15)
        result.append(np.einsum('fm,ftm->ft',weights.conj(),z))
    return np.stack(result,-1).astype(np.complex64)


def reconstruct(row,protocol):
    sources=row['source_files'];dry,rate=sf.read(row['target_source_file'],dtype='float32')
    if rate!=SR:raise ValueError('Wrong clean source rate')
    signals=[dry]+[np.load(p)['query'][:len(dry)].astype(np.float32) for p in sources[1:]]
    responses=[np.load(protocol['valid_response_files'][i])['responses'][:2].mean(0) for i in row['response_indices']]
    images=[np.stack([signal.fftconvolve(s,h[:,ch])[:len(s)] for ch in range(16)],1).astype(np.float32) for s,h in zip(signals,responses)]
    target=images[0].copy();inter=sum(images[1:row['K']]).copy();n=len(target);width=round(n*row['imposed_overlap']);lo=(n-width)//2;hi=lo+width
    inter[:lo]=0;inter[hi:]=0;inter*=np.sqrt(np.sum(target[lo:hi,0]**2)*10**(-row['SIR']/10)/max(np.sum(inter[:,0]**2),1e-20))
    gain=.2/max(float(np.max(abs(target+inter))),1e-12);target*=gain;inter*=gain
    x=target+inter
    old,_=sf.read(Path(row['audio_artifact']).parent/'raw_mono.wav',dtype='float32')
    if not np.allclose(x[:,0],old,atol=3e-7,rtol=1e-5):raise ValueError('Reconstructed mixture differs from paired original input')
    return x,target[:,0],inter[:,0]


def run(args):
    prior=Path(args.prior).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    source=prior/'measured_rir_spatial';old_protocol=json.loads((source/'protocol.json').read_text())
    old=[json.loads(s) for s in (source/'trials.jsonl').read_text().splitlines()]
    cases=[r for r in old if r['method']=='delay_sum' and r['variant']=='16ch']
    if args.limit:cases=cases[:args.limit]
    methods=[f'{kind}_{m}ch' for m in [2,4,8,16] for kind in ['mask','mvdr']]+['mvdr_duplicate_mono16','mvdr_phase_perturbed16','mvdr_reference_phase16']
    model_dir=ROOT/'models/css/css-models/notsofar/conformer1.0/sc'
    dump(out/'protocol.json',dict(cases=[{k:r[k] for k in ['repeat','K','SIR','imposed_overlap']} for r in cases],expected=len(cases)*len(methods),methods=methods,
        neural_checkpoint_sha256=sha(next(model_dir.glob('*.pt'))),neural_config_sha256=sha(next(model_dir.glob('*.yaml'))),
        architecture='Identical frozen single-channel Conformer for each real microphone; align estimated speaker-mask permutations against channel 0 using L1 Hungarian assignment; average masks over available microphones',
        mask_output='Consensus mask times reference-channel STFT',mvdr='Same consensus masks estimate soft target/interference covariance; full-clip Souden MVDR, trace-scaled 1e-6 loading, reference channel 0',
        weights='Exactly the same neural checkpoint for every microphone and channel-count condition; no retraining or unseen channel padding',
        channel_subsets={str(m):list(range(m)) for m in [2,4,8,16]},
        subset_limitation='Fixed PCM-prefix subsets, not optimized subarray selection; number and selected observation positions vary together',
        input='Reconstruct original 200 fixed measured-response mixtures; verify reference channel against saved original waveform',
        controls='Duplicate-mono uses the same channel-0 mask; phase/reference-phase perturbations hold full-array consensus masks fixed and change beamformer observations only',
        ASR='Every estimate peak matched to the same mixture reference-channel peak before shared ASR',
        target='Original reference-microphone source image; oracle best output assignment only at scoring',
        limitation='New shared-encoder mask-consensus pipeline; not a pretrained variable-channel spatial encoder or SpatialNet; global mask alignment/covariance are acausal',
        physical_playback=False,source_protocol_sha256=sha(source/'protocol.json')))
    from css.helpers import load_css_model
    from css.css import separate_and_stitch,CssCfg
    network=load_css_model(model_dir)[0].eval()
    models=AcousticModels(asr=True,embedding=False);count=0
    for row in cases:
        case_id=f"{row['repeat']}_{row['K']}_{row['SIR']}_{row['imposed_overlap']}";dest=out/case_id;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():count+=len(methods);continue
        x,ref,inter=reconstruct(row,old_protocol);n=len(x);cost=GpuCost();started=time.perf_counter();masks=[];costs=[]
        for ch in range(16):
            t=time.perf_counter()
            _,side=separate_and_stitch(x[None,:,ch:ch+1],network,SR,torch.device('cuda'),CssCfg(show_progressbar=False))
            mask=side['mask_stitched'][0].numpy()
            masks.append(mask if ch==0 else align_masks(masks[0],mask));costs.append(time.perf_counter()-t)
        resource=cost.finish();mask_seconds=time.perf_counter()-started
        network.cpu();z=network.stft(torch.from_numpy(x[None]))[0].numpy()
        masks=np.stack(masks);frames=min(z.shape[1],masks.shape[2]);z=z[:,:frames];masks=masks[:,:,:frames]
        pooled={m:masks[:m].mean(0) for m in [2,4,8,16]}
        np.savez_compressed(dest/'consensus_masks.npz',**{f'm{m}':v for m,v in pooled.items()})
        estimates={};times={}
        def invert(spectra):
            tensor=torch.from_numpy(spectra.transpose(2,0,1).copy())
            return [model_output_length(y,n) for y in network.istft(tensor).numpy()]
        for m in [2,4,8,16]:
            t=time.perf_counter();estimates[f'mask_{m}ch']=invert(pooled[m]*z[:,:,:1]);times[f'mask_{m}ch']=sum(costs[:m])+time.perf_counter()-t
            t=time.perf_counter();estimates[f'mvdr_{m}ch']=invert(mask_mvdr(z[:,:,:m],pooled[m]));times[f'mvdr_{m}ch']=sum(costs[:m])+time.perf_counter()-t
        rng=np.random.default_rng(202611160+row['repeat']);phase=rng.uniform(-np.pi,np.pi,z.shape);phase[:,:,0]=0;phase[0]=0;phase[-1]=0
        controls=[('duplicate_mono',np.repeat(z[:,:,:1],16,axis=-1),masks[0]),('phase_perturbed',z*np.exp(1j*phase),pooled[16]),('reference_phase',abs(z)*np.exp(1j*np.angle(z[:,:,:1])),pooled[16])]
        for name,obs,mask in controls:
            t=time.perf_counter();key='mvdr_'+name+'16';estimates[key]=invert(mask_mvdr(obs,mask));times[key]=(costs[0] if name=='duplicate_mono' else sum(costs))+time.perf_counter()-t
        results={};baseline=sisdr(ref.copy(),x[:,0].copy())
        for method in methods:
            streams=estimates[method];scores=[sisdr(ref.copy(),y.copy()) for y in streams];selected=best_scored_stream(scores);y=streams[selected]
            sf.write(dest/(method+'.wav'),y,SR,subtype='FLOAT')
            normalized=y*(float(np.max(abs(x[:,0])))/max(float(np.max(abs(y))),1e-12))
            tr=models.transcribe(normalized)
            results[method]=dict(si_sdr=scores[selected],si_sdri=scores[selected]-baseline if scores[selected] is not None else None,
                quality=quality(ref,y,SR),target_wer=wer(row['reference_text'],tr['text']),asr=tr,
                projection_leakage_db=leakage(ref,inter,y),seconds=times[method],rtf=times[method]/(n/SR),selected_stream=selected)
        dump(dest/'result.json',dict(case={k:row[k] for k in ['repeat','K','SIR','imposed_overlap','reference_text','target_source_file']},conditions=results,
            source_audio_artifact=row['audio_artifact'],original_reference_sha256=sha(Path(row['audio_artifact']).parent/'raw_mono.wav'),
            mask_seconds=mask_seconds,encoder_channel_seconds=costs,encoder_gpu_cost=resource))
        count+=len(results);progress('neural_channel_extension',case=case_id,completed=count)
    if count!=len(cases)*len(methods):raise ValueError('Incomplete neural channel grid')
    dump(out/'completion.json',dict(status='completed',cases=len(cases),conditions=count,expected=len(cases)*len(methods),new_audio_playback=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int);run(p.parse_args())
