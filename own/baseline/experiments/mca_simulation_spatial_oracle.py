"""Hold the recording and TF masks fixed while measuring microphone-subset and mask oracles."""
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform,original_functions
from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest,write_jsonl
from evaluation.metrics import si_sdr
from experiments.mca_original_simulation import INPUT,ROOT,example

OUT=ROOT/'spatial_oracle'
SUBSETS={'adjacent_pair':[0,1], 'four_even':[0,2,4,6], 'full':[0,1,2,3,4,5,6]}


def subset_mvdr(mix,speech,noise,functions):
    masks=functions['make_wta'](speech,noise)
    z=mix.transpose(1,2,0)
    # The released code fixes only the diagonal floor at seven channels. All remaining
    # WTA/beam coefficient/reference conventions are retained in this subset ablation.
    mats=np.stack([np.einsum('FT,FTM,FTm->FMm',m,z,z.conj())+np.eye(len(mix))[None]*1e-15 for m in masks])
    return np.stack([functions['get_bf'](mix,functions['calc_bfcoeffs'](mats[-1]+mats[:-1][np.arange(len(speech))!=i].sum(0),mats[i]))
                     for i in range(len(speech))])


def waveform(spectrum):
    window=np.hanning(1025)[:-1]
    frames=np.fft.irfft(spectrum,n=1024,axis=0)
    n=256*(frames.shape[1]-1)+1024
    output=np.zeros(n);weight=np.zeros(n)
    for i in range(frames.shape[1]):
        part=slice(i*256,i*256+1024)
        output[part]+=window*frames[:,i];weight[part]+=window**2
    return output[1024:-1024]/weight[1024:-1024]


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    model=MCSeparator(channels=7,speakers=3)
    model.load_state_dict(torch.load(ROOT/'separator.pt',map_location='cpu',weights_only=True)['model'])
    model.eval()
    f=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=f.STFT(1024,256,window='hann',normalize=True)
    fn=original_functions()
    spec=dict(input_sha256=digest(INPUT),pilot_sha256=digest(ROOT/'summary.json'),checkpoint_sha256=digest(ROOT/'separator.pt'),
        seed=2026,subsets=SUBSETS,physical_reference=0,
        oracle_masks='At reference mic 0, compute four magnitudes of early image for each of three slots and the combined residual mixture minus sum(early images). Normalize by their sum per TF bin, output zero when total is zero. These masks use ground truth.',
        comparison='Both mask types receive the same crop and the same physical reference 0. Compute learned masks once from all seven microphones and known activity. The subset changes only the beamforming input. Full reference-0 subset must reproduce cited beamformer. Reference-channel sensitivity uses full-array cyclic permutations with the same masks fixed at ref 0, scores each against its own physical reference. No cost-saving or independent-speaker claims.',
        scoring='Original annotated active slots on common interior samples only. Fraction positive counts strictly positive SI-SDR gain. Individual signals and clock fixed across subsets at reference 0.',
        runner_sha256=digest(__file__))
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('Changed oracle or subsets')
    lock.write_text(json.dumps(spec,indent=2)+'\n')
    all_rows=[];roundtrip=[]
    for row in json.loads(INPUT.read_text())['records']:
        if row['split']!='val':continue
        z,_,act,valid=example(row,stft)
        with torch.no_grad():ms=model(z,act)
        learned=(ms['speech_masks'][0].double().numpy(),ms['noise_mask'][0,None].double().numpy())
        original=z[0].permute(0,2,1).numpy().astype(np.complex128)
        meta=json.loads(Path(row['metadata']).read_text())['columns']
        with np.load(row['arrays']) as a:
            early=a['gt_spk_direct_early_echoes'].astype(np.float32)/float(meta['gt_spk_direct_early_echoes_scale']['values'])
            active=a['gt_spk_activity_scores'].copy()
            raw=a['mixture'].astype(np.float32)/float(meta['mixture_scale']['values'])
        with torch.no_grad():
            e=torch.complex(*stft(torch.from_numpy(early[:,0,:].T.copy())[None],cplx=True))[0].numpy()
        src=np.abs(e);rest=np.abs(original[0]-e.sum(0))
        denominator=src.sum(0)+rest
        ideal=(np.divide(src,denominator,out=np.zeros_like(src,dtype=np.float64),where=denominator>0),
               np.divide(rest,denominator,out=np.zeros_like(rest),where=denominator>0)[None])
        for tag,(sp,no) in [('learned',learned),('oracle',ideal)]:
            expected,_=beamform(original,sp,no)
            for name,indices in {**SUBSETS,'full_ref1':[1,2,3,4,5,6,0],'full_ref3':[3,4,5,6,0,1,2]}.items():
                ref=indices[0]
                tick=time.perf_counter();result=subset_mvdr(original[indices],sp,no,fn)
                seconds=time.perf_counter()-tick
                if name=='full':
                    maximum=float(abs(expected-result).max());roundtrip.append(maximum)
                    if maximum>1e-9:raise ValueError('Full configuration differs from cited beamformer')
                original_wave=waveform(original[ref]);region=slice(1024,1024+len(original_wave))
                if np.max(abs(original_wave-raw[region,ref]))>2e-5:raise ValueError('Unaligned channel reconstruction')
                for i,h in enumerate(result):
                    clean=early[region,ref,i].astype(float)
                    ok=(active[region,i]==1).any() and np.linalg.norm(clean)>1e-6
                    enhanced=waveform(h)
                    baseline=si_sdr(clean,original_wave) if ok else None
                    separated=si_sdr(clean,enhanced) if ok else None
                    all_rows.append(dict(source=row['source'],start=row['start_sample'],slot=i,mask=tag,subset=name,channels=indices,
                        reference=ref,active_samples=int((active[region,i]==1).sum()),coverage=bool(ok),raw=baseline,post=separated,
                        gain=separated-baseline if ok else None,output_RMS=float(np.sqrt(np.mean(enhanced**2))),all_slot_MVDR_seconds=seconds))
    write_jsonl(OUT/'source_actions.jsonl',all_rows)
    summary=[]
    for mask in ('learned','oracle'):
        for name in (*SUBSETS,'full_ref1','full_ref3'):
            v=[r for r in all_rows if r['coverage'] and r['mask']==mask and r['subset']==name]
            vals=np.array([r['gain'] for r in v])
            summary.append(dict(mask=mask,action=name,targets=len(v),improved=int((vals>0).sum()),mean_gain_dB=float(vals.mean())))
    import pandas as pd
    t=pd.DataFrame([r for r in all_rows if r['coverage'] and r['reference']==0])
    complement=[]
    for mask in ['learned','oracle']:
        pivot=t[t['mask']==mask].pivot(index=['source','start','slot'],columns='subset',values='gain')
        complement.append(dict(mask=mask,targets=len(pivot),best_fixed_mean_dB=float(pivot.mean().max()),
            best_fixed_action=pivot.mean().idxmax(),per_slot_oracle_gain_dB=float(pivot.max(axis=1).mean()),
            upper_if_raw_can_be_kept_dB=float(np.maximum(0,pivot.max(axis=1)).mean()),
            any_improved=int(pivot.gt(0).any(axis=1).sum()),best_fixed_improved=int(pivot.gt(0).sum().max())))
    res=dict(scenes=3,crops=6,source_action_rows=len(all_rows),scored_slots=t[['source','start','slot']].drop_duplicates().shape[0],
        results=summary,complementarity=complement,full_reference_parity_max=max(roundtrip),
        protocol_sha256=digest(lock),table_sha256=digest(OUT/'source_actions.jsonl'))
    (OUT/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps(res,indent=2),flush=True)


if __name__=='__main__':main()
