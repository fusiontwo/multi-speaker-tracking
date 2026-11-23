"""Independent differentiable frontends at identical frozen weights."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

OUT=Path('results/baseline_reanalysis/validation')


def phase():
    from flax import nnx
    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp
    from baselines.phasecoder.extractor import PhaseCoderExtractor,VENDOR
    local=PhaseCoderExtractor()
    from phasecoder_jax import model_hparams,phasecoder_model,checkpoint_utils
    # Reference weights through the author's Orbax path. Overlay schema only.
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        root=Path(tmp)
        template=phasecoder_model.PhasecoderModel(nnx.Rngs(params=321),model_hparams.HParams())
        with ocp.StandardCheckpointer() as saver:
            saver.save(root/'schema',nnx.state(template))
            saver.wait_until_finished()
        refpath=root/'ref'
        refpath.mkdir()
        for p in (VENDOR/'checkpoints/v1').iterdir():
            (refpath/p.name).symlink_to(p.resolve())
        for name in ('_METADATA','_CHECKPOINT_METADATA'):
            if (root/'schema'/name).exists() and not (refpath/name).exists():
                (refpath/name).symlink_to(root/'schema'/name)
        author=checkpoint_utils.load_model(refpath)
        xyz=jnp.array([[.01,.04,.02],[-.05,.02,.03],[.02,-.03,-.01]])
        x=jnp.asarray(np.random.default_rng(149).normal(0,.1,(1,4000,3)),dtype=jnp.float32)
        feat=local._features(x)
        geo=local._geometry(xyz)
        def scalar(outputs):
            return sum((k+1)*v[0,0] for k,v in enumerate(outputs))
        direct=lambda f,g:scalar(checkpoint_utils.eval_step(author,f,g))
        wrapped=lambda f,g:scalar(local._step(local.model,f,g))
        ref=jax.grad(direct,argnums=(0,1))(feat,geo)
        ours=jax.grad(wrapped,argnums=(0,1))(feat,geo)
        delta=[float(np.max(np.abs(a-b))) for a,b in zip(ref,ours)]
        eager=jax.grad(lambda f,g:scalar(author(f,g[None],train=False)),argnums=(0,1))(feat,geo)
        for a,b in zip(ref,ours):
            np.testing.assert_array_equal(a,b)
        return dict(input_shape=list(feat.shape),geometry_shape=list(geo.shape),weight=local.checkpoint_sha256,
                    feature_geometry_gradient_max_abs=delta,reference_peak=[float(np.max(np.abs(v))) for v in ref],
                    author_eager_vs_jit_max_abs=[float(np.max(np.abs(a-b))) for a,b in zip(eager,ref)])


def mca():
    import torch
    from baselines.mca_dcf_ds.repair_spatial_transfer import load_selected
    torch.manual_seed(149)
    net,_=load_selected()
    z=torch.randn(1,7,24,513,device='cuda',dtype=torch.complex64).requires_grad_()
    p=torch.rand(1,4,24,device='cuda',requires_grad=True)
    v=net(z,p)
    ans=torch.cat((v['speech_masks'],v['noise_mask'][:,None]),1)
    mag=z[:,:1].abs()
    delta=z[:,1:].angle()-z[:,:1].angle()
    feats=torch.cat((p[...,None].expand(-1,-1,-1,513),(mag-mag.mean(2,keepdim=True))/(mag.std(2,keepdim=True)+torch.finfo(mag.dtype).eps),
                      torch.atan2(delta.sin(),delta.cos())),1)
    ref=torch.stack(net.network(feats.transpose(2,3).flatten(1,2)),1)
    probe=torch.randn_like(ans)/ans.numel()
    args=(z,p,net.network.linear.weight)
    grad_ref=torch.autograd.grad((ref*probe).sum(),args)
    grad_local=torch.autograd.grad((ans*probe).sum(),args)
    for a,b in zip(grad_ref,grad_local):
        torch.testing.assert_close(a,b,rtol=.0005,atol=1.e-7)
    return dict(speech_noise_shape=list(ans.shape),output_max_abs=float((ref-ans).abs().max().detach()),
                stft_activity_projection_gradient_max_abs=[float((a-b).abs().max()) for a,b in zip(grad_ref,grad_local)],
                reference_peak=[float(a.abs().max()) for a in grad_ref])


def tiger():
    import torch
    from baselines.patse.supervised_inference import load_supervised
    from baselines.patse.tiger_backbone import load_backbone
    from evaluation.io import digest
    weight=Path('results/metrics/four_model_validation/patse/rooms_77.pt')
    net,_=load_supervised(weight,'cpu')
    original,_=load_backbone('checkpoints/tiger')
    original.separator.load_state_dict(net.separator.state_dict(),strict=True)
    original.eval();net.eval()
    torch.set_num_threads(2);torch.manual_seed(9918)
    x=torch.randn(1,len(net.bands),net.feature_dim,32,requires_grad=True)
    ref=original.separator(x);actual=net.separator(x)
    probe=torch.randn_like(ref)/ref.numel()
    grads=[]
    for sep,v in [(original.separator,ref),(net.separator,actual)]:
        grads.append(torch.autograd.grad((v*probe).sum(),(x,next(sep.parameters()))))
    delta=[(a-b).abs().max().item() for a,b in zip(*grads)]
    assert max(delta)==0 and torch.equal(ref,actual)
    return dict(weight=digest(weight),shape=list(x.shape),forward_max_abs=0.,input_and_parameter_gradient_max_abs=delta,
                gradient_peak=[a.abs().max().item() for a in grads[0]])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=['mca','phase','tiger'])
    model=parser.parse_args().model
    value={'mca':mca,'phase':phase,'tiger':tiger}[model]()
    (OUT/(model+'_gradient.json')).write_text(json.dumps(value,indent=2)+'\n')
