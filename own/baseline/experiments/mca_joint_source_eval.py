"""Score the joint checkpoint's estimated-activity masks and seven-channel MVDR on held-out sources."""
import importlib
from pathlib import Path
import time

import kaldiio
import numpy as np
import pandas as pd
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform
from baselines.mca_dcf_ds.session_nsd import BANK
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd, MCSeparator
from evaluation.io import digest
from evaluation.metrics import cluster_bootstrap, si_sdr
from experiments.figures import plt, save as save_figure
from experiments.mca_joint_original_crops import CFG, DATA, ROOT, PARENT, read, item
from experiments.mca_simulation_spatial_oracle import waveform
from scripts.serial_experiments import save


def main():
    trained=read(ROOT/'summary.json');cfg=read(CFG);ck=ROOT/'joint_final.pt'
    if trained['checkpoint_sha256']!=digest(ck):raise ValueError('Different joint weights')
    state=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
    torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    nsd,_=load_predecessor_nsd(PARENT);mc=MCSeparator(channels=7,speakers=3,conformer_config=state['conformer']).cuda()
    nsd.eval();mc.eval()
    native=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    front=native.STFT(cfg['stft_frame'],cfg['stft_hop'],window='hann',normalize=True)
    with kaldiio.ReadHelper('ark:'+BANK) as reader:bank=np.stack([v for _,v in reader]).reshape(-1,100).astype(np.float32)
    rng=np.random.default_rng(cfg['seed']);items=[]
    for r in read(DATA)['records']:
        key=r['split']+'/'+r['source']+'/'+str(r['start_sample'])
        folder=ROOT/'features'/key
        if read(folder/'complete.json')['status']!='ready':continue
        a=item(r,folder,front,bank,rng,cfg)
        if r['split']=='val' and a is not None:items.append((key,r,a))
    data=[];excluded={}
    for phase in ['initial','trained','trained_oracle_activity']:
        if phase=='trained':
            nsd.load_state_dict(state['nsd']);mc.load_state_dict(state['mc'])
        expected=read(ROOT/'training'/('epoch_00.json' if phase=='initial' else f"epoch_{cfg['epochs']:02d}.json"))['validation']
        expected={v['key']:v for v in expected}
        for key,r,a in items:
            tick=time.perf_counter()
            with torch.inference_mode():
                p=nsd(a['fbank'].cuda(),a['emb'].cuda(),a['prior'].cuda()).sigmoid()[:,:3].index_select(-1,a['select'].cuda())
                if phase=='trained_oracle_activity':p=a['labels'].cuda()
                masks=mc(a['mix'].cuda(),p);speech=masks['speech_masks'].cpu()
                check_mae=(speech[:,:,:,a['valid']]-a['ref'][:,:,:,a['valid']]).abs().mean().item()
                if phase!='trained_oracle_activity' and abs(check_mae-expected[key]['mask_mae'])>1e-5:
                    raise ValueError('Replayed checkpoint or initialization differs from training validation')
                spec=a['mix'][0].permute(0,2,1).numpy().astype(np.complex128)
                outs,_=beamform(spec,speech[0].numpy().astype(np.float64),masks['noise_mask'][0,None].cpu().numpy().astype(np.float64))
            ys=[waveform(v) for v in outs];raw=waveform(spec[0])
            params=read(r['metadata'])['columns']
            with np.load(r['arrays']) as z:
                a0=((len(z['mixture'])-cfg['mc_samples'])//(2*cfg['stft_hop']))*cfg['stft_hop']+cfg['stft_frame']
                span=slice(a0,a0+len(raw))
                mix=z['mixture'][span,0]/float(params['mixture_scale']['values'])
                early=z['gt_spk_direct_early_echoes'][span,0,:]/float(params['gt_spk_direct_early_echoes_scale']['values'])
                act=z['gt_spk_activity_scores'][span]
            if np.max(abs(mix-raw))>2e-5:raise ValueError('Score grids differ')
            elapsed=time.perf_counter()-tick
            for slot,y in enumerate(ys):
                if not np.any(act[:,slot]>0) or np.max(abs(early[:,slot]))==0:
                    excluded[(key,str(slot))]='no active source in scored interval'
                    continue
                ref=early[:,slot];baseline=si_sdr(ref,raw);after=si_sdr(ref,y)
                if not np.isfinite([baseline,after]).all():raise ValueError('Undefined source score')
                data.append(dict(phase=phase,session=r['source'],start_sample=r['start_sample']+a0,
                    slot=slot,samples=len(y),raw=baseline,post=after,gain=after-baseline,
                    active_samples=int((act[:,slot]>0).sum()),mask_mae=check_mae,window_cost_s=elapsed))
    frame=pd.DataFrame(data)
    piv=frame.pivot(index=['session','start_sample','slot'],columns='phase',values='gain')
    if piv.isna().any().any():raise ValueError('Unmatched held-out source conditions')
    choices=[('trained','initial','Joint training'),('trained_oracle_activity','trained','Reference activity')]
    summary=[];fig,ax=plt.subplots(figsize=(5.35,2.1),layout='constrained')
    for i,(right,left,label) in enumerate(choices):
        subset=(piv[right]-piv[left]).rename('delta').reset_index()
        row=cluster_bootstrap(subset.to_dict('records'),'delta',seed=cfg['seed'])
        summary.append(dict(comparison=label,**row))
        scene=subset.groupby('session').delta.mean()
        ax.scatter(scene,np.linspace(i-.1,i+.1,len(scene)),color='#8498a0',s=15,marker='o',label='Scene means' if i==0 else None)
        ax.plot(row['mean'],i,'D',color='#995437',ms=5,label='Pooled targets' if i==0 else None)
        if row['ci_low'] is not None:ax.hlines(i,row['ci_low'],row['ci_high'],color='#995437',lw=1.3)
    ax.axvline(0,lw=.8,color='#53595d',ls='--');ax.grid(axis='x',alpha=.18)
    ax.set(yticks=[0,1],yticklabels=[x[2] for x in choices],xlabel='Paired SI-SDR change (dB)',ylim=(1.4,-.4))
    fig.legend(frameon=False,ncol=2,loc='outside lower center',fontsize=7)
    name='mca_joint_training_heldout_sources'
    cap=(f"Matched native seven-channel simulation with {len(piv)} active target images. The first contrast compares "
         "identical network architectures and enrollment before and after joint NSD and MC training. The second "
         "replaces the trained NSD probabilities by the supplied source activity using the same trained Conformer "
         "and MVDR. Both conditions receive ideal enrollment. Points show scene means and pooled source means; "
         "horizontal segments are 95% scene-bootstrap intervals. Each window's raw and enhanced signals share "
         "the sample clock of the original microphone-zero early speech image.")
    save_figure(fig,name,cap,frame)
    save(ROOT/'source_evaluation.json',dict(figure=name,targets=len(piv),scenes=int(frame.session.nunique()),
              windows=len(items),excluded_slots=len(excluded),comparisons=summary,
              phase_means=frame.groupby('phase').gain.mean().to_dict(),weights_sha256=digest(ck),
              formula_training_sha256=digest(ROOT/'summary.json'),table_sha256=digest(Path('results/tables')/(name+'.csv'))))


if __name__=='__main__':
    main()
