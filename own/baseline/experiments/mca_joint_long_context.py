"""Joint 12.8-second optimization on the same original mixture/early-image scene pairs."""
import importlib
import os
from pathlib import Path
import time

import kaldiio
import numpy as np
import torch

from baselines.mca_dcf_ds.session_nsd import BANK
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd, MCSeparator
from baselines.mca_dcf_ds.windowed_nsd import WindowedNSD
from evaluation.io import digest
from experiments.mca_joint_features import DATA,ROOT as SHORT,read
from experiments.mca_joint_original_crops import item,run_group,summarize,PARENT
from scripts.serial_experiments import save

CFG=Path('configs/mca_joint_long_context.json')
ROOT=Path('results/metrics/mca_joint_long_context')


def inputs(cfg):
    torch.set_num_threads(2);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    nsd,_=load_predecessor_nsd(PARENT)
    settings=dict(attention_dim=512,attention_heads=cfg['attention_heads'],linear_units=1024,num_blocks=18,
                  kernel_size=33,dropout_rate=.1)
    mc=MCSeparator(channels=7,speakers=3,conformer_config=settings).cuda()
    native=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    front=native.STFT(cfg['stft_frame'],cfg['stft_hop'],window='hann',normalize=True)
    with kaldiio.ReadHelper('ark:'+BANK) as reader:
        bank=np.stack([v for _,v in reader]).reshape(-1,100).astype(np.float32)
    rng=np.random.default_rng(cfg['seed']);features=read(SHORT/'features.json')['receipts']
    partitions={'train':[],'val':[]};rows={}
    for r in read(DATA)['records']:
        key=r['split']+'/'+r['source']+'/'+str(r['start_sample']);folder=SHORT/'features'/key
        if digest(folder/'complete.json')!=features[key]:raise ValueError('Changed native frontend')
        receipt=read(folder/'complete.json')
        if receipt['status']!='ready':continue
        if digest(folder/'features.npz')!=receipt['features_sha256']:raise ValueError('Changed features')
        a=item(r,folder,front,bank,rng,dict(cfg,nsd_frames=receipt['frames']))
        if a is None:continue
        rows[key]=r;partitions[r['split']].append((key,a))
    if not all(partitions.values()):raise ValueError('Empty source partition')
    return WindowedNSD(nsd,cfg['nsd_window_frames'],cfg['nsd_window_hop']),mc,settings,partitions,rows


def checkpoint(target,data):
    temp=target.with_suffix('.tmp')
    with temp.open('wb') as f:
        torch.save(data,f);f.flush();os.fsync(f.fileno())
    temp.replace(target)


def main():
    cfg=read(CFG);ROOT.mkdir(parents=True,exist_ok=True)
    nsd,mc,settings,parts,rows=inputs(cfg)
    train=parts['train'];val=parts['val'];trace=ROOT/'epochs';trace.mkdir(exist_ok=True)
    files=[CFG,DATA,SHORT/'features.json',PARENT,Path(BANK),Path(__file__),Path('baselines/mca_dcf_ds/windowed_nsd.py'),
           Path('experiments/mca_joint_original_crops.py')]
    sig={str(f):digest(f) for f in files}
    opt=torch.optim.Adam([*nsd.parameters(),*mc.parameters()],lr=cfg['learning_rate'])
    resume=Path('/dev/shm/multispeaker_mca_12s_resume.pt')
    if resume.is_file():
        d=torch.load(resume,map_location='cpu',weights_only=True,mmap=True)
        if d['signature']!=sig:raise ValueError('Different long-window optimizer state')
        nsd.model.load_state_dict(d['nsd']);mc.load_state_dict(d['mc']);opt.load_state_dict(d['optimizer'])
        torch.set_rng_state(d['host_rng']);torch.cuda.set_rng_state_all(d['cuda_rng']);first=d['epoch']+1;del d
    else:
        first=1
        save(trace/'epoch_00.json',dict(validation=run_group(nsd,mc,None,val,0,cfg,False)))
    for epoch in range(first,cfg['epochs']+1):
        torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
        tr=run_group(nsd,mc,opt,train,epoch,cfg,True);va=run_group(nsd,mc,None,val,epoch,cfg,False)
        elapsed=time.perf_counter()-tick;peak=torch.cuda.max_memory_allocated()
        save(trace/f'epoch_{epoch:02d}.json',dict(epoch=epoch,training=tr,validation=va,
              wall_s=elapsed,peak_gpu_bytes=peak))
        print(epoch,summarize(tr),summarize(va),peak,flush=True)
        if epoch%5==0:
            state=dict(nsd=nsd.model.state_dict(),mc=mc.state_dict(),epoch=epoch,signature=sig,conformer=settings)
            if epoch<cfg['epochs']:
                checkpoint(resume,dict(state,optimizer=opt.state_dict(),host_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
            else:
                checkpoint(ROOT/'final_weights.pt',state)
    epochs=[trace/f'epoch_{e:02d}.json' for e in range(1,cfg['epochs']+1)]
    save(ROOT/'summary.json',dict(epochs=len(epochs),updates=sum(len(read(p)['training']) for p in epochs),
        train_scenes=len({rows[k]['source'] for k,_ in train}),validation_scenes=len({rows[k]['source'] for k,_ in val}),
        train_windows=len(train),validation_windows=len(val),before=summarize(read(trace/'epoch_00.json')['validation']),
        after=summarize(read(epochs[-1])['validation']),peak_gpu_bytes=max(read(p)['peak_gpu_bytes'] for p in epochs),
        training_wall_s=sum(read(p)['wall_s'] for p in epochs),minimum_mask_to_nsd_gradient=min(r['mask_to_activity_gradient_norm'] for p in epochs for r in read(p)['training']),
        weights_sha256=digest(ROOT/'final_weights.pt'),epoch_sha256={p.name:digest(p) for p in [trace/'epoch_00.json',*epochs]},
        inputs=sig,device=torch.cuda.get_device_name(),scope=cfg['scope']))
    if resume.is_file():resume.unlink()


if __name__=='__main__':
    main()
