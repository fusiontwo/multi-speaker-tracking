"""Full-size MC adaptation with native noise supervision and a frequency-aligned SC warm start."""
from contextlib import contextmanager, nullcontext
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

from baselines.mca_dcf_ds.components import mc_features
from baselines.mca_dcf_ds.repair_noise_head import BASE, noise_target
from baselines.mca_dcf_ds.train_four_stream import align_slots, predictions
from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest
from experiments.mca_joint_long_context import CFG, inputs, checkpoint
from experiments.mca_joint_original_crops import PARENT
from scripts.serial_experiments import save

OUT=BASE.parent/'mca_spatial_repair'
PREFIX='css_model.executor.nnet.'


class TransferredMC(MCSeparator):
    """MCA Eq. 6 input order with the reference magnitude normalization used by the SC encoder."""
    def forward(self,stft,activity):
        if stft.shape[1]!=self.channels or stft.shape[-1]!=513 or activity.shape!=(stft.shape[0],4,stft.shape[2]):
            raise ValueError('Expected the 4-stream, 7-channel, 513-bin MC layout')
        stack=mc_features(stft,activity,self.reference)
        eps=torch.finfo(torch.float32).eps
        magnitude=stack[:,4:5].clamp_min(eps)
        norm=(magnitude-magnitude.mean(2,keepdim=True))/(magnitude.std(2,keepdim=True)+eps)
        ordered=torch.cat([stack[:,:4],norm,stack[:,5:]],1)
        features=ordered.permute(0,1,3,2).flatten(1,2)
        masks=torch.stack(self.network(features),1)
        return dict(speech_masks=masks[:,:4],noise_mask=masks[:,4])


def extend_rows(v):
    """Exact source weights at common frequencies; initialize each additional row by linear interpolation."""
    out=v.new_empty((5,513,*v.shape[2:]))
    out[:,::2]=v;out[:,1::2]=(v[:,:-1]+v[:,1:])*.5
    return out


def initialize(model,source):
    native={k[len(PREFIX):]:v for k,v in source.items() if k.startswith(PREFIX)}
    dst=model.network.state_dict()
    changed={k for k,v in dst.items() if k not in native or native[k].shape!=v.shape}
    expected={'input_bias','input_scale','conformer.embed.0.weight','linear.weight','linear.bias'}
    if set(dst)!=set(native) or changed!=expected:raise ValueError('Unrecognized source/target architecture difference')
    for k in set(dst)-changed:dst[k]=native[k]
    embed='conformer.embed.0.weight'
    projection=dst[embed].reshape(512,11,513).zero_()
    for parent,child in enumerate([4,0,1,2,3]):
        projection[:,child,::2]=native[embed].reshape(512,5,257)[:,parent]
        for key,default in [('input_bias',0.),('input_scale',1.)]:
            dst[key].reshape(11,513)[child,::2]=native[key].reshape(5,257)[parent]
    for k in ['linear.weight','linear.bias']:
        dst[k]=extend_rows(native[k].reshape(5,257,*native[k].shape[1:])).reshape_as(dst[k])
    model.network.load_state_dict(dst,strict=True)
    # Independent identity test on the learned input/output basis, before fine tuning.
    x=torch.randn(3,11,513,generator=torch.Generator().manual_seed(2026))
    orig=x[:,[4,0,1,2,3],::2].flatten(1)
    def first(feat,state):
        return F.linear((feat+state['input_bias'].reshape(-1))*state['input_scale'].reshape(-1),state[embed],state['conformer.embed.0.bias'])
    e1=(first(orig,native)-first(x.flatten(1),dst)).abs().max().item()
    h=torch.randn(4,512,generator=torch.Generator().manual_seed(42))
    e2=(F.linear(h,dst['linear.weight'],dst['linear.bias']).reshape(4,5,513)[:,:,::2]-F.linear(h,native['linear.weight'],native['linear.bias']).reshape(4,5,257)).abs().max().item()
    if max(e1,e2)>1e-3:raise ValueError('Common-frequency projection parity failed')
    return dict(restored_unchanged=len(dst)-len(changed),mapped=sorted(changed),projector_max_abs=e1,head_max_abs=e2)


def load_selected():
    summary=json.loads((OUT/'summary.json').read_text())
    if digest(OUT/'selected.pt')!=summary['checkpoint_sha256']:raise ValueError('Wrong spatial repair weights')
    ck=torch.load(OUT/'selected.pt',map_location='cpu',weights_only=True,mmap=True)
    if ck['protocol_sha256']!=digest(OUT/'protocol.json'):raise ValueError('Invalid repair protocol')
    net=TransferredMC(channels=7,speakers=4,conformer_config=ck['conformer'])
    net.load_state_dict(ck['mc'],strict=True)
    return net.cuda().eval(),ck


@contextmanager
def private_batch_norm_state(module):
    # Recomputed training forwards must use current batch statistics without
    # advancing the running buffers a second time.
    saved=[]
    for m in module.modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats:
            for key in ('running_mean','running_var','num_batches_tracked'):
                value=getattr(m,key);saved.append((m,key,value));setattr(m,key,value.clone())
    try:
        yield
    finally:
        for m,key,value in saved:setattr(m,key,value)


def checkpoint_training_forward(module):
    forward=module.forward
    def run(*args,**kwargs):
        if not module.training or not torch.is_grad_enabled():
            return forward(*args,**kwargs)
        return recompute(forward,*args,use_reentrant=False,context_fn=lambda:(nullcontext(),private_batch_norm_state(module)),**kwargs)
    module.forward=run


def main():
    OUT.mkdir(parents=True,exist_ok=True);cfg=json.loads(CFG.read_text())
    if (OUT/'summary.json').exists():raise FileExistsError('Completed corrected weights exist')
    torch.cuda.set_per_process_memory_fraction(.42)
    nsd,unused,settings,parts,records=inputs(cfg);del unused
    parent=torch.load(BASE/'selected.pt',map_location='cpu',weights_only=True,mmap=True)
    if digest(BASE/'selected.pt')!=json.loads((BASE/'summary.json').read_text())['checkpoint_sha256']:raise ValueError('NSD parent changed')
    nsd.model.load_state_dict(parent['nsd'],strict=True);del parent
    model=TransferredMC(channels=7,speakers=4,conformer_config=settings)
    original=torch.load(PARENT,map_location='cpu',weights_only=True,mmap=True)
    parity=initialize(model,original['model']);del original
    model.cuda()
    checkpoint_training_forward(nsd.model)
    for layer in model.network.conformer.encoders:checkpoint_training_forward(layer)
    front=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature').STFT(1024,256,window='hann',normalize=True)
    protocol=dict(profile='local_transfer_with_native_noise_labels',updates=240,epochs=20,seed=2026,lr=.0001,
        stages=parity,nsd_initialization=digest(BASE/'selected.pt'),SC_initialization=digest(PARENT),arch=settings,
        train=[k for k,_ in parts['train']],val=[k for k,_ in parts['val']],label_sources={k:records[k]['arrays_sha256'] for k in records},
        code=digest(__file__),objective='Eq. 5 speech-mask MAE plus NSD BCE, plus noise-mask MAE from the cited official NOTSOFAR mask-domain recipe (unit weight, clipped noise only).',
        selection='Minimum validation loss among epochs 1-20. All 24 original windows have measured gt_noise. Independent training and validation scenes.',
        differences='Local transfer initialization. Correct order of ref magnitude and four activity groups; shared bin spacing mapped from the released 512-point SC frontend to 1024-point MC. All native MC dimensions active during training. IPD connections start at zero and are trained. Exact author MC initialization is unavailable.')
    save(OUT/'protocol.json',protocol)
    for split in parts:
        for key,item in parts[split]:item['noise']=noise_target(records[key],front,item['mix'])
    opt=torch.optim.Adam([*model.parameters(),*nsd.parameters()],lr=cfg['learning_rate'],foreach=False)
    def loop(train,epoch):
        nsd.train(train);model.train(train);data=parts['train' if train else 'val'];rng=np.random.default_rng([2026,epoch]);scores=[]
        for ix in (rng.permutation(len(data)) if train else range(len(data))):
            key,item=data[ix];perm=torch.as_tensor(rng.permutation(4) if train else np.arange(4))
            a={k:v.cuda() for k,v in align_slots(item,perm).items()}
            if train:opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                terms,masks=predictions(nsd,model,a)
                noise=F.l1_loss(masks['noise_mask'][0],a['noise'])
                value=terms['total']+noise
                if train:
                    value.backward()
                    grad=model.network.linear.weight.grad.reshape(5,513,512).abs().sum((1,2))
                    spatial_grad=model.network.conformer.embed[0].weight.grad.reshape(512,11,513)[:,5:].abs().sum()
                    if not torch.all(grad>0) or not spatial_grad>0:raise ValueError('An output head or IPD input has no supervision')
                    torch.nn.utils.clip_grad_norm_([*model.parameters(),*nsd.parameters()],float('inf'),error_if_nonfinite=True)
                    opt.step()
            scores.append([value.item(),noise.item(),terms['mask_mae'].item(),terms['bce'].item()])
        return dict(zip(['total','noise','speech','diarization'],np.mean(scores,axis=0)))
    best=float('inf');history=[];start=perf_counter()
    for epoch in range(21):
        tr=loop(True,epoch) if epoch else None
        dev=loop(False,epoch);history.append(dict(epoch=epoch,train=tr,dev=dev,seconds=perf_counter()-start))
        if epoch and dev['total']<best:
            best=dev['total'];best_epoch=epoch
            checkpoint(OUT/'selected.pt',dict(nsd=nsd.model.state_dict(),mc=model.state_dict(),conformer=settings,slots=4,epoch=epoch,
                    feature_profile='sc_magnitude_mvn',protocol_sha256=digest(OUT/'protocol.json')))
        save(OUT/'history.json',history);print(epoch,dev,flush=True)
    save(OUT/'summary.json',dict(best_epoch=best_epoch,updates=240,seconds=perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        checkpoint_sha256=digest(OUT/'selected.pt'),protocol_sha256=digest(OUT/'protocol.json'),history=digest(OUT/'history.json')))

if __name__=='__main__':
    main()
