"""Fit the previously unsupervised Eq. 7 noise output on labeled official train crops."""
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baselines.mca_dcf_ds.train_four_stream import align_slots
from baselines.mca_dcf_ds.upstream import MCSeparator
from evaluation.io import digest
from experiments.mca_joint_long_context import CFG, inputs, checkpoint
from scripts.serial_experiments import save

BASE=Path('results/metrics/baseline_qualification/mca_four')
OUT=BASE.parent/'mca_noise_repair'


def noise_target(record,stft,mix):
    meta=json.loads(Path(record['metadata']).read_text())['columns']
    if digest(record['arrays'])!=record['arrays_sha256']:
        raise ValueError('Changed native supervision')
    with np.load(record['arrays']) as data:
        noise=data['gt_noise'][:,0].astype('float32')/float(meta['gt_noise_scale']['values'])
    numerator=torch.complex(*stft(torch.from_numpy(noise)[None],cplx=True)).abs()[0]
    mag=mix[0,0].abs().T.contiguous()
    if numerator.shape!=mag.shape or not torch.all(mag>0):
        raise ValueError('Native noise and mixture frames differ')
    # The organizer mask objective allows clipping the target at the mixture
    # magnitude. Preserve the existing speech objective and use this option only for noise.
    return (numerator/mag).clamp_max(1)


def model_from_repair(summary,model_directory,device):
    parent=Path(summary['parent_checkpoint'])
    if digest(parent)!=summary['parent_sha256'] or digest(model_directory/'noise.pt')!=summary['checkpoint_sha256']:
        raise ValueError('Mismatched parent or corrected head')
    full=torch.load(parent,map_location='cpu',weights_only=True,mmap=True)
    state=torch.load(model_directory/'noise.pt',map_location='cpu',weights_only=True)
    if state['protocol_sha256']!=digest(model_directory/'protocol.json'):raise ValueError('Changed repair protocol')
    model=MCSeparator(channels=7,speakers=4,conformer_config=full['conformer'])
    model.load_state_dict(full['mc'],strict=True)
    with torch.no_grad():
        model.network.linear.weight[-513:].copy_(state['weight'])
        model.network.linear.bias[-513:].copy_(state['bias'])
    return model.to(device).eval(),full


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(CFG.read_text())
    native=json.loads((BASE/'summary.json').read_text())
    parent=BASE/'selected.pt'
    if digest(parent)!=native['checkpoint_sha256']:raise ValueError('Changed parent')
    torch.cuda.set_per_process_memory_fraction(.26)
    saved=torch.load(parent,map_location='cpu',weights_only=True,mmap=True)
    nsd,old,settings,parts,records=inputs(cfg);del old
    nsd.model.load_state_dict(saved['nsd']);nsd.eval()
    model=MCSeparator(channels=7,speakers=4,conformer_config=settings)
    model.load_state_dict(saved['mc']);model.cuda().eval()
    native_feature=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    front=native_feature.STFT(1024,256,window='hann',normalize=True)
    proto=dict(parent=str(parent),parent_sha256=digest(parent),code=digest(__file__),split_sources={k:[name for name,_ in v] for k,v in parts.items()},
               schedule=dict(epochs=20,learning_rate=1e-4,seed=2026),official_loss_source=digest('vendor/notsofar_challenge/css/training/train.py'),
               policy='Fit only 513 noise rows on native annotated gt_noise at microphone 0. The speaker heads, input features, NSD, WTA and MVDR remain those of the failed checkpoint. Validation chooses minimum noise MAE. No ASR or real meeting scores enter selection.')
    save(OUT/'protocol.json',proto)
    cached={};hidden=[]
    hook=model.network.linear.register_forward_pre_hook(lambda module,args:hidden.append(args[0].detach().cpu()))
    begin=perf_counter()
    with torch.inference_mode():
        for split,rows in parts.items():
            cached[split]=[]
            for key,item in rows:
                x={k:v.cuda() for k,v in align_slots(item,torch.arange(4)).items()}
                prob=nsd(x['fbank'],x['emb'],x['prior']).sigmoid().index_select(-1,x['select'])
                model(x['mix'],prob)
                h=hidden.pop();n=noise_target(records[key],front,item['mix'])
                cached[split].append((h[0],n.T.contiguous()))
    hook.remove()
    head=nn.Linear(512,513)
    with torch.no_grad():
        head.weight.copy_(model.network.linear.weight[-513:]);head.bias.copy_(model.network.linear.bias[-513:])
    del model,nsd,saved
    head.cuda();opt=torch.optim.Adam(head.parameters(),lr=1e-4)
    def run(split,epoch,train):
        rng=np.random.default_rng([2026,epoch]);scores=[]
        rows=cached[split]
        for i in (rng.permutation(len(rows)) if train else range(len(rows))):
            h,n=rows[i]
            with torch.set_grad_enabled(train):
                v=F.l1_loss(head(h.cuda()).sigmoid(),n.cuda())
                if train:
                    opt.zero_grad(set_to_none=True);v.backward();opt.step()
                scores.append(v.item())
        return float(np.mean(scores))
    hist=[];best=float('inf')
    for epoch in range(21):
        fit=run('train',epoch,True) if epoch else None
        val=run('val',epoch,False)
        hist.append(dict(epoch=epoch,train=fit,val=val))
        if epoch and val<best:
            best=val;best_epoch=epoch
            checkpoint(OUT/'noise.pt',dict(weight=head.weight.detach().cpu(),bias=head.bias.detach().cpu(),protocol_sha256=digest(OUT/'protocol.json')))
    save(OUT/'summary.json',dict(history=hist,best_epoch=best_epoch,seconds=perf_counter()-begin,training_windows=len(cached['train']),
        validation_windows=len(cached['val']),updates=20*len(cached['train']),parent_checkpoint=str(parent),parent_sha256=digest(parent),
        checkpoint_sha256=digest(OUT/'noise.pt'),status='Noise objective repaired; target-separation acceptance pending.'))


if __name__=='__main__':
    main()
