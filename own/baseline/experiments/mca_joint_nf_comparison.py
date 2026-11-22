"""Compare training with near-field microphone sources at equal updates and held-out source targets."""
import argparse
import importlib
from pathlib import Path
import time

import kaldiio
import numpy as np
import pandas as pd
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform
from baselines.mca_dcf_ds.session_nsd import BANK
from evaluation.io import digest
from evaluation.metrics import cluster_bootstrap,si_sdr
from experiments.figures import plt,save as save_figure
from experiments.mca_joint_long_context import CFG as LONG_CFG,ROOT as CONTROL,inputs,checkpoint
from experiments.mca_joint_original_crops import run_group,summarize
from baselines.mca_dcf_ds.paper_objective import ratio_mask_target
from experiments.mca_joint_features import read
from experiments.mca_near_field_training_data import CFG,OUT
from experiments.mca_simulation_spatial_oracle import waveform
from scripts.serial_experiments import save


def native_room_window(row,folder,stft,bank,rng,cfg):
    """Keep genuine silent input and score only frames where the printed joint objective exists."""
    if digest(row['arrays'])!=row['arrays_sha256']:raise ValueError('Changed room audio')
    with np.load(row['arrays']) as files:
        mixture=files['mixture'].astype(np.float32)/32768
        early=files['gt_spk_direct_early_echoes'][:,0,:].astype(np.float32)/32768
        tags=files['gt_spk_activity_scores']
    if len(mixture)!=cfg['mc_samples']:raise ValueError('Different input duration')
    with np.load(folder/'features.npz') as features:
        fb=features['fbank'];vectors=bank[rng.choice(len(bank),4,replace=False)].copy()
        vectors[features['enrolled_slots']]=features['ivectors']
    times=np.arange(len(fb))*cfg['hop_nsd_samples']
    prior=np.zeros((4,len(times)),np.float32);prior[:3]=tags[times].T>0
    prior[:,(prior.sum(0)>1)|(tags[times]==0).any(1)]=0
    def spectrum(x):return torch.complex(*stft(torch.from_numpy(x.T.copy())[None],cplx=True))
    with torch.no_grad():
        z=spectrum(mixture);signal=spectrum(early).abs();denominator=z[:,0].abs()
        available=denominator.gt(0).all(dim=1)[0]
        target=torch.zeros_like(signal)
        target[...,available]=ratio_mask_target(signal[...,available],denominator[...,available])
    centers=cfg['stft_frame']//2+np.arange(z.shape[-1])*cfg['stft_hop']
    select=centers//cfg['hop_nsd_samples']
    if select.max()>=len(fb):raise ValueError('Uncontained near-field frame')
    label=tags[centers].T;annotated=torch.from_numpy((label!=0).all(axis=0));valid=annotated & available
    if not valid.any():raise ValueError('No fully defined annotated frames')
    support=dict(frames=len(valid),annotation_eligible=int(annotated.sum()),used=int(valid.sum()),
                 excluded_from_annotated=int((annotated & ~available).sum()),zero_tf_bins=int(denominator.eq(0).sum()))
    return dict(fbank=torch.from_numpy(fb.T.copy())[None],emb=torch.from_numpy(vectors)[None],
                prior=torch.from_numpy(prior)[None],select=torch.from_numpy(select),ref=target,
                mix=z.permute(0,1,3,2),labels=torch.from_numpy(label>0).float()[None],valid=valid),support


def training_inputs(parts,records,cfg):
    native=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=native.STFT(cfg['stft_frame'],cfg['stft_hop'],window='hann',normalize=True)
    with kaldiio.ReadHelper('ark:'+BANK) as reader:bank=np.stack([v for _,v in reader]).reshape(-1,100).astype(np.float32)
    rng=np.random.default_rng(cfg['seed'])
    near=read(OUT/'features.json')
    # Keep the position of the replaced crop in the deterministic per-epoch permutation.
    replacements=iter(near['records']);first={};result=[];support={}
    for key,a in parts['train']:
        scene=records[key]['source']
        if scene not in first:
            first[scene]=records[key]['start_sample'];result.append((key,a));continue
        if records[key]['start_sample']<=first[scene]:raise ValueError('Original crops are out of source order')
        r=next(replacements);d=OUT/'inputs'/r['source'];native_features=read(d/'complete.json')
        if digest(d/'complete.json')!=near['receipts'][r['source']]:raise ValueError('Changed near-field crop')
        x,support[r['source']]=native_room_window(r,d,stft,bank,rng,cfg)
        if x['fbank'].shape[-1]!=native_features['frames']:raise ValueError('Changed source frontend clock')
        result.append((r['source'],x))
    if next(replacements,None) is not None or len(first)!=len(near['records']):raise ValueError('Room/scene count mismatch')
    return result,support


def train():
    cfg=read(LONG_CFG);nsd,mc,model_cfg,parts,records=inputs(cfg);valid=parts['val']
    cohort,support=training_inputs(parts,records,cfg)
    fingerprint={str(p):digest(p) for p in [CFG,LONG_CFG,OUT/'features.json',CONTROL/'summary.json',Path(__file__)]}
    root=OUT/'epochs';root.mkdir(exist_ok=True);resume=OUT/'resume.pt';first=1
    opt=torch.optim.Adam([*nsd.parameters(),*mc.parameters()],lr=cfg['learning_rate'])
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=True,mmap=True)
        if s['signature']!=fingerprint:raise ValueError('Different source or training fingerprint')
        nsd.model.load_state_dict(s['nsd']);mc.load_state_dict(s['mc']);opt.load_state_dict(s['optimizer'])
        torch.set_rng_state(s['host_rng']);torch.cuda.set_rng_state_all(s['cuda_rng']);first=s['epoch']+1;del s
    else:
        initial=run_group(nsd,mc,None,valid,0,cfg,False)
        actual=read(CONTROL/'epochs/epoch_00.json')['validation']
        if [z['key'] for z in actual]!=[z['key'] for z in initial] or not np.allclose(
                [z['mask_mae'] for z in actual],[z['mask_mae'] for z in initial],atol=1e-6,rtol=0):
            raise ValueError('Different initialization or held-out inputs')
        save(root/'epoch_00.json',dict(validation=initial))
    for epoch in range(first,cfg['epochs']+1):
        torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
        batch=run_group(nsd,mc,opt,cohort,epoch,cfg,True);val=run_group(nsd,mc,None,valid,epoch,cfg,False)
        save(root/f'epoch_{epoch:02d}.json',dict(epoch=epoch,training=batch,validation=val,
            seconds=time.perf_counter()-t,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        print(epoch,summarize(batch),summarize(val),flush=True)
        if epoch%5==0:
            s=dict(nsd=nsd.model.state_dict(),mc=mc.state_dict(),conformer=model_cfg,epoch=epoch,signature=fingerprint)
            if epoch<cfg['epochs']:
                checkpoint(resume,dict(s,optimizer=opt.state_dict(),host_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
            else:checkpoint(OUT/'final_weights.pt',s)
    epochs=sorted(root.glob('epoch_*.json'));history=[read(z) for z in epochs[1:]]
    if len(history)!=cfg['epochs'] or any(len(z['training'])!=len(parts['train']) for z in history):raise ValueError('Incomplete update accounting')
    control=read(CONTROL/'summary.json')
    info=dict(near_field_frame_support=support,updates=sum(len(z['training']) for z in history),epochs=len(history),training_roster=[k for k,_ in cohort],
        validation_keys=[k for k,_ in valid],minimum_mask_to_nsd_gradient=min(y['mask_to_activity_gradient_norm'] for z in history for y in z['training']),
        peak_gpu_bytes=max(z['peak_gpu_bytes'] for z in history),stage_wall_s=sum(z['seconds'] for z in history),
        initial=summarize(read(epochs[0])['validation']),final=summarize(history[-1]['validation']),
        control_final=control['after'],epoch_sha256={p.name:digest(p) for p in epochs},
        weights_sha256=digest(OUT/'final_weights.pt'),inputs=fingerprint,scope=read(CFG)['selection'])
    if info['updates']!=control['updates']:raise ValueError('Different optimizer budgets')
    save(OUT/'training.json',info)
    if resume.is_file():resume.unlink()


def score():
    cfg=read(LONG_CFG);training=read(OUT/'training.json');ck=OUT/'final_weights.pt'
    if digest(ck)!=training['weights_sha256']:raise ValueError('Changed source model')
    model=torch.load(ck,map_location='cpu',weights_only=True,mmap=True);nsd,mc,_,parts,records=inputs(cfg)
    nsd.model.load_state_dict(model['nsd']);mc.load_state_dict(model['mc']);del model
    nsd.eval();mc.eval()
    original=read(CONTROL/'source_evaluation.json');table=Path('results/tables')/(original['figure']+'.csv')
    if digest(table)!=original['table_sha256']:raise ValueError('Changed control beamformer outputs')
    control=pd.read_csv(table).query('phase=="12.8 s joint training"').set_index(['session','window','slot'])
    expected={r['key']:r for r in read(OUT/'epochs'/f"epoch_{cfg['epochs']:02d}.json")['validation']};rows=[]
    for key,a in parts['val']:
        r=records[key];tick=time.perf_counter()
        with torch.inference_mode():
            prob=nsd(a['fbank'].cuda(),a['emb'].cuda(),a['prior'].cuda()).sigmoid()[:,:3].index_select(-1,a['select'].cuda())
            masks=mc(a['mix'].cuda(),prob);speech=masks['speech_masks'][0].cpu()
            loss=(speech[...,a['valid']]-a['ref'][0,...,a['valid']]).abs().mean().item()
            if abs(loss-expected[key]['mask_mae'])>1e-5:raise ValueError('Held-out checkpoint changed')
            spec=a['mix'][0].permute(0,2,1).numpy().astype(np.complex128)
            post,_=beamform(spec,speech.numpy().astype(float),masks['noise_mask'][0,None].cpu().numpy().astype(float))
        raw=waveform(spec[0]);start=cfg['stft_frame'];span=slice(start,start+len(raw))
        scales=read(r['metadata'])['columns']
        with np.load(r['arrays']) as z:
            if np.max(np.abs(raw-z['mixture'][span,0]/float(scales['mixture_scale']['values'])))>2e-5:raise ValueError('Different microphone clock')
            ref=z['gt_spk_direct_early_echoes'][span,0,:]/float(scales['gt_spk_direct_early_echoes_scale']['values'])
        for slot,v in enumerate(post):
            k=(r['source'],r['start_sample'],slot)
            if k not in control.index:continue
            base=si_sdr(ref[:,slot],raw);y=si_sdr(ref[:,slot],waveform(v));o=control.loc[k]
            if abs(base-o.raw)>1e-6 or not np.isfinite(y):raise ValueError('Mismatched validation source')
            rows.append(dict(session=k[0],window=k[1],slot=slot,raw_SI_SDR=base,original_gain=o.gain,
                             near_field_gain=y-base,delta=y-base-o.gain,score_wall_s=time.perf_counter()-tick))
    frame=pd.DataFrame(rows)
    if len(frame)!=len(control) or len(frame.drop_duplicates(['session','window','slot']))!=len(frame):raise ValueError('Incomplete source pairing')
    b=cluster_bootstrap(rows,'delta',seed=cfg['seed']);figure='mca_near_field_training_sources'
    fig,ax=plt.subplots(figsize=(5.25,2.35),layout='constrained')
    means=frame.groupby('session').delta.mean().to_numpy();ax.scatter(means,np.arange(len(means)),s=15,color='#457c83',label='Scene mean')
    ax.hlines(len(means)+.25,b['ci_low'],b['ci_high'],color='#9a5238',lw=1.6)
    ax.scatter(b['mean'],len(means)+.25,marker='D',color='#9a5238',s=22,label='Pooled targets, 95% CI')
    ax.axvline(0,ls='--',color='#666',lw=.75);ax.set(yticks=np.r_[np.arange(len(means)),len(means)+.25],yticklabels=[str(i+1) for i in range(len(means))]+['All'],ylabel='Validation scene',xlabel='SI-SDR change with near-field training (dB)')
    fig.legend(loc='outside lower center',ncol=2,frameon=False,fontsize=7)
    save_figure(fig,figure,'Both 12.8-second training branches used the same model initialization and 240 updates. The second replaced six original training crops with six independent native rooms rendered from verified near-field training microphones. Points show paired SI-SDR changes against identical direct-plus-early source targets in held-out original simulations. The interval resamples whole scenes. Room diversity and source-domain composition both change.',frame)
    save(OUT/'source_evaluation.json',dict(figure=figure,targets=len(frame),scenes=frame.session.nunique(),contrast=b,
        original_gain=frame.original_gain.mean(),near_field_gain=frame.near_field_gain.mean(),training_sha256=digest(OUT/'training.json'),
        control_sha256=digest(CONTROL/'source_evaluation.json'),table_sha256=digest(Path('results/tables')/(figure+'.csv'))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','score']);a=p.parse_args()
    train() if a.stage=='train' else score()
