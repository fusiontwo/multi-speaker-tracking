"""Train both real NSD and MC networks through predicted activity on aligned simulation crops."""
import importlib
from pathlib import Path
import os
import time

import kaldiio
import numpy as np
import torch

from baselines.mca_dcf_ds.paper_objective import paper_joint_loss, ratio_mask_target
from baselines.mca_dcf_ds.session_nsd import BANK
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd, MCSeparator
from evaluation.io import digest
from experiments.mca_joint_features import CFG, DATA, ROOT, read
from experiments.mca_reconstructed_teacher import PARENT
from scripts.serial_experiments import save


def item(r,folder,stft,bank,rng,cfg):
    params=read(r['metadata'])['columns']
    if digest(r['arrays'])!=r['arrays_sha256']:raise ValueError('Native waveform changed')
    with np.load(r['arrays']) as a:
        mix=a['mixture'].astype(np.float32)/float(params['mixture_scale']['values'])
        early=a['gt_spk_direct_early_echoes'][:,0,:].astype(np.float32)/float(params['gt_spk_direct_early_echoes_scale']['values'])
        tags=a['gt_spk_activity_scores'].copy()
    with np.load(folder/'features.npz') as f:
        fbank=f['fbank'];iv=f['ivectors'];slots=f['enrolled_slots']
    f0=(len(fbank)-cfg['nsd_frames'])//2
    sample0=((len(mix)-cfg['mc_samples'])//(2*cfg['stft_hop']))*cfg['stft_hop']
    fb=fbank[f0:f0+cfg['nsd_frames']]
    decision=(np.arange(len(fb))+f0)*cfg['hop_nsd_samples']
    prior=np.zeros((4,len(decision)),np.float32)
    prior[:3]=tags[decision].T>0
    prior[:,(prior.sum(0)>1) | (tags[decision]==0).any(1)]=0
    iv4=bank[rng.choice(len(bank),4,replace=False)].copy()
    iv4[slots]=iv
    section=slice(sample0,sample0+cfg['mc_samples'])
    with torch.no_grad():
        def spectrum(signal):
            return torch.complex(*stft(torch.from_numpy(signal.T.copy())[None],cplx=True))
        z=spectrum(mix[section]);ref=ratio_mask_target(spectrum(early[section]).abs(),z[:,0].abs())
    centers=sample0+cfg['stft_frame']//2+np.arange(z.shape[-1])*cfg['stft_hop']
    selection=centers//cfg['hop_nsd_samples']-f0
    if selection.min()<0 or selection.max()>=len(fb):raise ValueError('Uncontained central separator frames')
    label=tags[centers].T
    valid=(label!=0).all(0)
    if not valid.any():return None
    return dict(fbank=torch.from_numpy(fb.T.copy())[None],emb=torch.from_numpy(iv4)[None],
                prior=torch.from_numpy(prior)[None],select=torch.as_tensor(selection),ref=ref,
                mix=z.permute(0,1,3,2),labels=torch.from_numpy(label>0).float()[None],valid=torch.from_numpy(valid))


def run_group(nsd,mc,optimizer,items,epoch,cfg,train):
    nsd.train(train);mc.train(train)
    order=np.random.default_rng([cfg['seed'],epoch]).permutation(len(items)) if train else range(len(items))
    rows=[]
    for i in order:
        key,original=items[i]
        a={k:v.to('cuda') for k,v in original.items()}
        with torch.set_grad_enabled(train):
            if train:optimizer.zero_grad(set_to_none=True)
            probability=nsd(a['fbank'],a['emb'],a['prior']).sigmoid()[:,:3].index_select(-1,a['select'])
            masks=mc(a['mix'],probability)
            valid=a['valid'];speech=masks['speech_masks']
            loss=paper_joint_loss(probability[:,:,valid],a['labels'][:,:,valid],speech[:,:,:,valid],a['ref'][:,:,:,valid],cfg['lambda'])
            grad=None
            if train:
                grad=float(torch.autograd.grad(loss['mask_mae'],probability,retain_graph=True)[0].norm())
                loss['total'].backward()
                if mc.network.linear.weight.grad[-513:].abs().max()!=0:raise ValueError('Unexpected direct noise-head supervision')
                native_grad=torch.nn.utils.clip_grad_norm_(nsd.parameters(),float('inf'),error_if_nonfinite=True)
                mask_grad=torch.nn.utils.clip_grad_norm_(mc.parameters(),float('inf'),error_if_nonfinite=True)
                if min(float(native_grad),float(mask_grad),grad)<=0:raise ValueError('Detached NSD/separator objective')
                optimizer.step()
        rows.append(dict(key=key,frames=int(valid.sum()),mask_mae=float(loss['mask_mae'].detach()),
                         activity_bce=float(loss['bce'].detach()),total=float(loss['total'].detach()),
                         mask_to_activity_gradient_norm=grad))
    return rows


def summarize(rows):
    return {k:sum(r['frames']*r[k] for r in rows)/sum(r['frames'] for r in rows) for k in ('mask_mae','activity_bce','total')}


def main():
    cfg=read(CFG)
    torch.set_num_threads(2);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    features=read(ROOT/'features.json')['receipts'];data=read(DATA)['records']
    rng=np.random.default_rng(cfg['seed'])
    nsd,loaded=load_predecessor_nsd(PARENT)
    modelcfg=dict(attention_dim=512,attention_heads=cfg['attention_heads'],linear_units=1024,num_blocks=18,
                  kernel_size=33,dropout_rate=.1)
    mc=MCSeparator(channels=7,speakers=3,conformer_config=modelcfg).to('cuda')
    native=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=native.STFT(cfg['stft_frame'],cfg['stft_hop'],window='hann',normalize=True)
    with kaldiio.ReadHelper('ark:'+BANK) as reader:bank=np.stack([v for _,v in reader]).reshape(-1,100).astype(np.float32)
    partitions={'train':[],'val':[]};excluded={}
    for r in data:
        key=r['split']+'/'+r['source']+'/'+str(r['start_sample']);folder=ROOT/'features'/key
        rec=read(folder/'complete.json')
        if digest(folder/'complete.json')!=features[key]:raise ValueError('Changed frontend receipt')
        if rec['status']!='ready':excluded[key]=rec['reason'];continue
        a=item(r,folder,stft,bank,rng,cfg)
        if a is None:excluded[key]='No fully determinate central frame';continue
        partitions[r['split']].append((key,a))
    if not all(partitions.values()):raise ValueError('No matched data in one native split')
    signature=dict(config=digest(CFG),features=digest(ROOT/'features.json'),code=digest(__file__),
                   model_source=digest('baselines/mca_dcf_ds/upstream.py'),equation=digest('baselines/mca_dcf_ds/paper_objective.py'),
                   native_src=digest('vendor/nsd_ms2s/local/model_S2S_weight_input_DIM.py'),parent=digest(PARENT),padding=digest(BANK))
    trace=ROOT/'training';trace.mkdir(exist_ok=True)
    optimizer=torch.optim.Adam([*nsd.parameters(),*mc.parameters()],lr=cfg['learning_rate'])
    valid=partitions['val'];resume=Path('/dev/shm/multispeaker_mca_joint_checkpoint.pt')
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if signature!=state['signature']:raise ValueError('Different joint checkpoint')
        nsd.load_state_dict(state['nsd']);mc.load_state_dict(state['mc']);optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['host_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        first=state['epoch']+1;del state
    else:
        save(trace/'epoch_00.json',dict(validation=run_group(nsd,mc,None,valid,0,cfg,False),signature=signature))
        first=1
    for epoch in range(first,cfg['epochs']+1):
        tick=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        tr=run_group(nsd,mc,optimizer,partitions['train'],epoch,cfg,True)
        va=run_group(nsd,mc,None,valid,epoch,cfg,False)
        rec=dict(epoch=epoch,train=tr,validation=va,train_means=summarize(tr),validation_means=summarize(va),
                 seconds=time.perf_counter()-tick,peak_gpu_bytes=torch.cuda.max_memory_allocated(),signature=signature)
        save(trace/f'epoch_{epoch:02d}.json',rec)
        print(epoch,rec['train_means'],rec['validation_means'],flush=True)
        if epoch%5==0:
            target=ROOT/'joint_final.pt' if epoch==cfg['epochs'] else resume
            tmp=target.with_suffix('.tmp')
            state=dict(nsd=nsd.state_dict(),mc=mc.state_dict(),optimizer=optimizer.state_dict(),host_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all(),epoch=epoch,signature=signature,conformer=modelcfg)
            with tmp.open('wb') as f:
                torch.save(state,f);f.flush();os.fsync(f.fileno())
            tmp.replace(target);del state
    epochs=[trace/f'epoch_{i:02d}.json' for i in range(1,cfg['epochs']+1)]
    initial=read(trace/'epoch_00.json');final=read(epochs[-1])
    save(ROOT/'summary.json',dict(epochs=cfg['epochs'],updates=sum(len(read(p)['train']) for p in epochs),
         train_windows=len(partitions['train']),validation_windows=len(valid),excluded=excluded,
         validation_before=summarize(initial['validation']),validation_after=final['validation_means'],
         minimum_mask_to_activity_gradient=min(r['mask_to_activity_gradient_norm'] for p in epochs for r in read(p)['train']),
         native_nsd_tensors=loaded['state_tensors'],conformer=modelcfg,param_counts=dict(nsd=sum(p.numel() for p in nsd.parameters()),mc=sum(p.numel() for p in mc.parameters())),
         epochs_sha256={p.name:digest(p) for p in epochs},checkpoint_sha256=digest(ROOT/'joint_final.pt'),
         peak_gpu_bytes=max(read(p)['peak_gpu_bytes'] for p in epochs),training_wall_s=sum(read(p)['seconds'] for p in epochs),
         device=torch.cuda.get_device_name(),inputs=signature,scope=cfg['scope']))
    if resume.exists():resume.unlink()


if __name__=='__main__':
    main()
