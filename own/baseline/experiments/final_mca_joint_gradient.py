"""Replay a registered four-slot training example without changing either saved model."""
import argparse
import importlib
import json
from pathlib import Path

import torch
from baselines.mca_dcf_ds.repair_spatial_transfer import (
    CFG, align_slots, checkpoint_training_forward, inputs, load_selected, noise_target, predictions)
from evaluation.io import digest


def measure():
    nsd, unused, _, splits, records=inputs(json.loads(CFG.read_text()))
    del unused
    model,ck=load_selected()
    nsd.model.load_state_dict(ck['nsd'],strict=True)
    nsd.train(); model.train()
    checkpoint_training_forward(nsd.model)
    for layer in model.network.conformer.encoders:
        checkpoint_training_forward(layer)
    key,item=splits['train'][0]
    front=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    noise=noise_target(records[key],front.STFT(1024,256,window='hann',normalize=True),item['mix']).cuda()
    perm=torch.tensor([1,3,0,2])
    example={k:v.cuda() for k,v in align_slots(item,perm).items()}
    assert torch.equal(example['labels'][:,1],torch.zeros_like(example['labels'][:,1]))
    terms,masks=predictions(nsd,model,example)
    total=terms['total']+(masks['noise_mask'][0]-noise).abs().mean()
    total.backward()
    gradient={}
    for name,net in [('nsd',nsd),('mc',model)]:
        g=[v.grad for v in net.parameters() if v.grad is not None]
        assert len(g)>0 and all(torch.isfinite(v).all() for v in g)
        gradient[name]=dict(nonzero_tensor_count=sum(v.count_nonzero().item()>0 for v in g),
                            norm=sum(v.double().square().sum().item() for v in g)**.5)
        assert gradient[name]['norm']>0
    heads=model.network.linear.weight.grad.reshape(5,513,-1)
    norms=heads.flatten(1).norm(dim=1).tolist()
    assert min(norms)>0
    return dict(source=key,arrays_sha256=digest(records[key]['arrays']),permutation=perm.tolist(),
                loss=float(total.detach()),noise_target_max=float(noise.max()),gradient=gradient,
                projection_gradient_norm_speech_then_noise=norms,updates=0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.parse_args().output.write_text(json.dumps(measure(),indent=2)+'\n')
