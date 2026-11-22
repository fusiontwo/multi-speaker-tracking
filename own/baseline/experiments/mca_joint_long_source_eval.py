"""Compare joint checkpoints on identical 12.8 s source images and fixed seven-channel beamforming."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform
from evaluation.io import digest
from evaluation.metrics import cluster_bootstrap, si_sdr
from experiments.figures import plt,save as save_figure
from experiments.mca_joint_long_context import CFG,ROOT,SHORT,inputs,read
from experiments.mca_simulation_spatial_oracle import waveform
from scripts.serial_experiments import save


def main():
    cfg=read(CFG);finished=read(ROOT/'summary.json')
    nsd,mc,_,parts,rows=inputs(cfg);nsd.eval();mc.eval()
    del parts['train']
    checkpoints={'3 s joint training':(SHORT/'joint_final.pt',read(SHORT/'summary.json')['checkpoint_sha256']),
                 '12.8 s joint training':(ROOT/'final_weights.pt',finished['weights_sha256'])}
    scores=[];skipped=set();original=ROOT/'epochs'
    for phase in ['Initialization',*checkpoints]:
        expected=None
        if phase in checkpoints:
            p,sha=checkpoints[phase]
            if digest(p)!=sha:raise ValueError('Different model bytes')
            model=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
            nsd.model.load_state_dict(model['nsd']);mc.load_state_dict(model['mc']);del model
        if phase!='3 s joint training':
            log=original/('epoch_00.json' if phase=='Initialization' else f"epoch_{cfg['epochs']:02d}.json")
            expected={r['key']:r['mask_mae'] for r in read(log)['validation']}
        for key,a in parts['val']:
            r=rows[key];tick=time.perf_counter()
            with torch.inference_mode():
                act=nsd(a['fbank'].cuda(),a['emb'].cuda(),a['prior'].cuda()).sigmoid()[:,:3].index_select(-1,a['select'].cuda())
                masks=mc(a['mix'].cuda(),act)
                speech=masks['speech_masks'][0].cpu()
                check=(speech[...,a['valid']]-a['ref'][0,...,a['valid']]).abs().mean().item()
                if expected and abs(check-expected[key])>1e-5:raise ValueError('Native model score changed')
                spec=a['mix'][0].permute(0,2,1).numpy().astype(np.complex128)
                enhanced,_=beamform(spec,speech.numpy().astype(float),masks['noise_mask'][0,None].cpu().numpy().astype(float))
            raw=waveform(spec[0]);offset=cfg['stft_frame'];span=slice(offset,offset+len(raw))
            meta=read(r['metadata'])['columns']
            with np.load(r['arrays']) as z:
                mic=z['mixture'][span,0]/float(meta['mixture_scale']['values'])
                refs=z['gt_spk_direct_early_echoes'][span,0,:]/float(meta['gt_spk_direct_early_echoes_scale']['values'])
                activity=z['gt_spk_activity_scores'][span]
            grid=float(np.max(np.abs(mic-raw)))
            if grid>2e-5:raise ValueError('Raw waveform clock mismatch')
            for slot,v in enumerate(enhanced):
                ref=refs[:,slot]
                if not np.any(activity[:,slot]>0) or not np.max(np.abs(ref)):
                    skipped.add((key,slot));continue
                output=waveform(v);base=si_sdr(ref,raw);score=si_sdr(ref,output)
                if not np.isfinite([base,score]).all():raise ValueError('Undefined matched source quality')
                scores.append(dict(session=r['source'],window=r['start_sample'],slot=slot,phase=phase,
                    samples=len(raw),absolute_start=r['start_sample']+offset,raw=base,enhanced=score,
                    gain=score-base,roundtrip=grid,mask_mae=check,stage_wall_s=time.perf_counter()-tick))
    table=pd.DataFrame(scores);wide=table.pivot(index=['session','window','slot'],columns='phase',values='gain')
    if wide.isna().any().any():raise ValueError('Unpaired source outcome')
    contrasts=[('Initialization','3 s joint training'),('Initialization','12.8 s joint training'),('3 s joint training','12.8 s joint training')]
    stats=[];fig,ax=plt.subplots(figsize=(6.4,2.75),layout='constrained')
    for i,(before,after) in enumerate(contrasts):
        pairs=(wide[after]-wide[before]).rename('delta').reset_index()
        stat=cluster_bootstrap(pairs.to_dict('records'),'delta',seed=cfg['seed'])
        stats.append(dict(before=before,after=after,**stat))
        by_scene=pairs.groupby('session').delta.mean()
        ax.scatter(by_scene,i+np.linspace(-.09,.09,len(by_scene)),s=16,color='#8498a0',label='Scene means' if i==0 else None)
        ax.hlines(i,stat['ci_low'],stat['ci_high'],color='#9a5238',lw=1.8)
        ax.plot(stat['mean'],i,marker='D',ms=5,color='#9a5238',label='Pooled targets, 95% CI' if i==0 else None)
    ax.set(yticks=range(3),yticklabels=['3 s vs. initialization','12.8 s vs. initialization','12.8 s vs. 3 s training'],ylim=(2.4,-.45),xlabel='Paired SI-SDR change at 12.8 s inference (dB)')
    ax.axvline(0,ls='--',color='#6a7070',lw=.8);ax.grid(axis='x',alpha=.19);fig.legend(loc='outside lower center',ncol=2,frameon=False,fontsize=7)
    name='mca_joint_window_training_quality'
    save_figure(fig,name,'All models receive the same 12.8-second held-out simulator windows, oracle source enrollment, native-window NSD probabilities and seven-channel MVDR. The two reconstructed training branches have the same architecture, training scene roster and update count. The longer branch also supervises more time per update and uses overlapping NSD windows. Dots identify scene means. Intervals resample scenes, keeping their target slots together.',table)
    save(ROOT/'source_evaluation.json',dict(figure=name,targets=len(wide),windows=len(parts['val']),scenes=table.session.nunique(),excluded_slots=len(skipped),
        comparisons=stats,means=table.groupby('phase').gain.mean().to_dict(),worst_roundtrip=table.roundtrip.max(),
        table_sha256=digest(Path('results/tables')/(name+'.csv')),training_sha256=digest(ROOT/'summary.json'),short_training_sha256=digest(SHORT/'summary.json'),driver_sha256=digest(__file__)))


if __name__=='__main__':
    main()
