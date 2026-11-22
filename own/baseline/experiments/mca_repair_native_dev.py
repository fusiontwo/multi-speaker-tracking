"""Source-identity-preserving validation on the 12 pre-existing official validation crops."""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform
from baselines.mca_dcf_ds.train_four_stream import align_slots
from baselines.mca_dcf_ds.repair_noise_head import BASE
from evaluation.io import digest
from evaluation.metrics import si_sdr
from experiments.mca_joint_features import read
from experiments.mca_joint_long_context import inputs,CFG
from experiments.mca_separation_acceptance import load_model
from experiments.mca_simulation_spatial_oracle import waveform
from scripts.serial_experiments import save

OUT=BASE.parent/'mca_acceptance'/'native_dev'


def main():
    OUT.mkdir(exist_ok=True,parents=True);cfg=read(CFG);torch.cuda.set_per_process_memory_fraction(.31)
    nsd,unused,_,parts,records=inputs(cfg);del unused
    before=pd.read_csv(BASE/'validation_sources.csv').set_index(['window','slot'],verify_integrity=True)
    rows=[]
    for mode in ('noise','transfer'):
        model,checkpoint=load_model(mode);nsd.model.load_state_dict(checkpoint['nsd']);nsd.eval()
        for key,item in parts['val']:
            x={k:v.cuda() for k,v in align_slots(item,torch.arange(4)).items()}
            with torch.inference_mode():
                prob=nsd(x['fbank'],x['emb'],x['prior']).sigmoid().index_select(-1,x['select'])
                masks=model(x['mix'],prob)
            m=masks['speech_masks'][0].cpu().numpy().astype(float);noise=masks['noise_mask'][0,None].cpu().numpy().astype(float)
            spec=item['mix'][0].permute(0,2,1).numpy().astype(np.complex128);y,_=beamform(spec,m,noise)
            raw=waveform(spec[0]);r=records[key];scale=read(r['metadata'])['columns']['gt_spk_direct_early_echoes_scale']['values']
            with np.load(r['arrays']) as z:ref=z['gt_spk_direct_early_echoes'][1024:1024+len(raw),0,:]/float(scale)
            for k in range(3):
                t=ref[:,k]
                if np.mean(t**2)<=1e-12:continue
                v=before.loc[(key,k)]
                if abs(si_sdr(t,raw)-v.raw)>1e-6:raise ValueError('Different paired source or clock')
                s=si_sdr(t,waveform(y[k]))
                rows.append(dict(profile=mode,scene=r['source'],window=key,slot=k,raw=v.raw,before=v.separated,after=s,gain=s-v.raw))
        del model,checkpoint
    df=pd.DataFrame(rows);df.to_csv(OUT/'paired.csv',index=False)
    results={}
    for mode,g in df.groupby('profile'):
        if len(g)!=36:raise ValueError('Incomplete native development cohort')
        scene=g.groupby('scene')[['gain']].agg(['sum','count']).to_numpy();rng=np.random.default_rng(2026)
        boot=scene[rng.integers(len(scene),size=(4000,len(scene)))].sum(1)
        results[mode]=dict(targets=len(g),scenes=len(scene),raw=g.raw.mean(),before=g.before.mean(),after=g.after.mean(),
                gain=g.gain.mean(),improved=int((g.gain>0).sum()),gain_ci95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist())
    save(OUT/'summary.json',dict(results=results,table=digest(OUT/'paired.csv'),baseline=digest(BASE/'validation_sources.csv'),
         scope='Pre-existing 12 native validation crops, 36 source images, identity fixed by enrollment and native NSD. These same scenes selected the repair checkpoint. No Test WER measured here.'))


if __name__=='__main__':
    main()
