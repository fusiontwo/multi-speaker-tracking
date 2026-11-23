"""Frozen-weight, no-update checks against paper equations and the pinned NBSS trainer."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F

from evaluation.io import digest, read_jsonl, load_audio


def grad_norms(model):
    groups = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        assert torch.isfinite(p.grad).all(), name
        group = name.split('.')[0]
        groups[group] = groups.get(group, 0.) + float(p.grad.double().square().sum())
    return {key: value**.5 for key, value in groups.items()}


def patse():
    from baselines.patse.supervised_inference import load_supervised
    from baselines.patse.components import activity_aware_loss
    weight = Path('results/metrics/four_model_validation/patse/rooms_77.pt')
    net, state = load_supervised(weight, 'cpu')
    # Independently generate two plane-wave delays. Channel 0 is the target reference.
    t = torch.arange(8192, dtype=torch.float32)
    gate = (t > 1700) & (t < 6700)
    target = .08 * torch.sin(t * .074) * gate
    waves = torch.stack([target.roll(i) + .09 * torch.sin((t+i)*.131) for i in range(4)])
    bins = torch.arange(net.win//2+1)
    phase = torch.stack([(j-i)*2*torch.pi*bins/net.win for i in range(4) for j in range(i+1,4)])[None]
    y = net(waves[None], phase)[0]
    loss = activity_aware_loss(y, target, ~gate, 1e-8)
    e = (y[gate]-target[gate]).square().sum()
    ref = .005 * (10/np.log(10)) * torch.log(y[~gate].square().sum()+1e-8)
    ref += (10/np.log(10)) * (torch.log(e+1e-8)-torch.log(target[gate].square().sum()))
    d = torch.autograd.grad(ref, y, retain_graph=True)[0]
    local = torch.autograd.grad(loss, y, retain_graph=True)[0]
    loss.backward()
    norms = grad_norms(net)
    assert all(norms[k]>0 for k in ['audio_encoder','mcff','spatial_encoder','separator','conditioner','decoder'])
    assert abs(float((loss-ref).detach())) < 2e-5 and float((local-d).abs().max())<1e-4
    return dict(weight=digest(weight), state_keys=len(state['state_dict']), per_group_gradient_norm=norms,
                loss=float(loss.detach()), loss_delta=float((loss-ref).detach().abs()), waveform_grad_delta=float((local-d).abs().max()))


def spatial():
    from baselines.spatialnet.system import load_trained, SpatialSystem
    net, ck = load_trained('results/metrics/spatialnet_full_source_recovery/epoch_001.pt')
    official = SpatialSystem(ck['config'])
    official.load_state_dict(ck['state_dict'],strict=True)
    # The local branch recomputes each block on backward. Official trainer calls arch once.
    net.train()
    official.train()
    src = Path('vendor/nbss/SharedTrainer.py')
    cls = next(n for n in ast.parse(src.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name=='TrainModule')
    fn = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    ns={'torch':torch}
    exec(compile('from __future__ import annotations\n'+ast.unparse(fn),str(src),'exec'),ns)
    trainer = SimpleNamespace(stft=official.stft,norm=official.norm,arch=official.arch,loss=official.loss,
                              channels=ck['config']['channels'],ref_channel=ck['config']['reference'])
    audio=torch.randn(1,7,2304)*.05
    targets=torch.stack((audio[:,3]*.6,audio[:,0]*.4),1)
    y=net(audio)
    z=ns['forward'](trainer,audio)[0]
    loss=net.supervised_loss(audio,targets)[0]
    eps=torch.finfo(y.dtype).eps
    costs=[10*torch.log10(((z-t).square().sum()+eps)/(t.square().sum()+eps)) for t in (targets,targets.flip(1))]
    ref=torch.stack(costs).min()
    loss.backward()
    ref.backward()
    a,b=dict(net.named_parameters()),dict(official.named_parameters())
    assert a.keys()==b.keys() and all(p.grad is not None for p in a.values())
    error=max(float((p.grad-b[k].grad).abs().max()) for k,p in a.items())
    assert torch.equal(y,z) and abs(float((loss-ref).detach()))<1e-5 and error<1e-4
    return dict(checkpoint_keys=len(ck['state_dict']), parameter_tensors=len(a),output_max_abs=float((y-z).detach().abs().max()),
                loss=float(loss.detach()),loss_delta=float((loss-ref).detach().abs()),parameter_gradient_max_abs=error)


def mca():
    from baselines.mca_dcf_ds.components import distillation
    from baselines.mca_dcf_ds.paper_objective import paper_joint_loss,ratio_mask_target
    # The derivative of w log(w/z) is -w (1-z) for a sigmoid student.
    l=torch.linspace(-7.,7.,45,dtype=torch.float64).reshape(1,3,15).requires_grad_()
    t=torch.linspace(0.,1.,45,dtype=l.dtype).reshape_as(l).requires_grad_()
    y=(l>1.4).to(l.dtype)
    parts=distillation(l,t,y)
    actual,teacher=torch.autograd.grad(parts['total'],(l,t),allow_unused=True)
    expected=(.995*(l.sigmoid()-y)-.005*t.detach()*(1-l.sigmoid()))/l.numel()
    masks=torch.rand(1,3,4,15,dtype=l.dtype,requires_grad=True)
    mix=torch.rand(1,4,15,dtype=l.dtype)+.001
    src=torch.rand_like(masks)
    target=ratio_mask_target(src,mix)
    cost=paper_joint_loss(l.sigmoid(),y,masks,target)['total']
    dl,dm=torch.autograd.grad(cost,(l,masks))
    diffs=dict(distillation=float((actual-expected).detach().abs().max()),bce=float((dl-(l.sigmoid()-y)/l.numel()).detach().abs().max()),
               mae=float((dm-(masks-src/mix[:,None]).sign()/masks.numel()).detach().abs().max()))
    assert teacher is None and max(diffs.values())<1e-12
    return dict(teacher_gradient=None,mask_target_max=float(target.max()),gradient_deltas=diffs)


def beyond():
    from baselines.beyond_der.run import load_checkpoint
    from baselines.beyond_der.data import features
    from baselines.beyond_der.model import decode_segments
    from baselines.beyond_der.train import loss_from_output
    spec=Path('checkpoints/beyond_der_local_baseline/averaged.pt')
    model, frontend, ck=load_checkpoint(spec,'cpu')
    inputs=read_jsonl('results/manifests/sessions.jsonl')
    rows=[]
    for ds in ('libricss','mcorec','notsofar','wolf'):
        s=next(v for v in inputs if v['dataset']==ds and v['split']==('unassigned' if ds=='wolf' else 'test'))
        rec=s['recordings'][0]
        wave,rate=load_audio(rec,0,16)
        if rate!=16000:
            assert rate==48000
            wave=resample_poly(wave,1,3,axis=0)
        x=features(wave,16000,frontend)
        with torch.no_grad():
            out=model(x[None]); prob=out['existence_logits'][0].sigmoid().tolist()
            count,turns=decode_segments(out,16.)
        assert count==next((i for i,v in enumerate(prob) if v<=.5),len(prob))
        rows.append(dict(dataset=ds,session=s['session'],recording=rec['recording'],source_rate=rate,
                         features=list(x.shape), first_stop=count,existence=prob, emitted_segments=len(turns),
                         scored=False))
    # Loss backpropagation through the nine-slot checkpoint, with two intermittent targets.
    x=x[:83]
    y=torch.zeros(83,2);y[10:45,0]=1;y[31:67,1]=1
    out=model(x[None])
    loss=loss_from_output(model,out,y,dict(alpha=2,pit_domain='first_reference_count',reduction='speaker',objective='hybrid'))
    loss.backward()
    norms=grad_norms(model)
    heads={k:float(v.grad.norm()) for k,v in model.attractor.existence.named_parameters()}
    assert min(norms.values())>0 and min(heads.values())>0
    train_groups=ck['training_provenance']['train_groups']
    evidence=json.loads((spec.parent/'feature_evidence.json').read_text())
    return dict(checkpoint=digest(spec),state_keys=len(ck['state_dict']),real=rows,head_gradient_norm=heads,
                parameter_group_norm=norms,training_groups=len(train_groups),
                cached_train_speaker_histogram=dict(Counter(len(v['speakers']) for v in evidence if v['split']=='train')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(219)
    result={}
    for f in (patse,spatial,mca,beyond):
        result[f.__name__]=f()
        a.output.write_text(json.dumps(result,indent=2)+'\n')
