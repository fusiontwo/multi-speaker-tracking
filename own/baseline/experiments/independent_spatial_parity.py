"""Evaluate the verbatim upstream trainer forward and trace all narrow/cross-band operations."""
import ast
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from experiments.independent_paths import AUDIT
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import soundfile as sf
import torch
from evaluation.io import digest, read_jsonl
from baselines.spatialnet.system import load_trained, SpatialSystem
from experiments.spatialnet_paper_streams import WEIGHTS

ROOT=Path('vendor/nbss')
OUT=AUDIT/'spatial_parity.json'

def source(path,commit):
    src=subprocess.check_output(['git','-C',str(ROOT),'show',f'{commit}:{path}'])
    assert src==(ROOT/path).read_bytes()
    return src

def main():
    torch.set_num_threads(2)
    torch.manual_seed(20261123)
    local,ck=load_trained(WEIGHTS[10000],'cpu')
    local.eval()
    commit=ck['config']['upstream_commit']
    tree=ast.parse(source('SharedTrainer.py',commit))
    for path in ('models/arch/SpatialNet.py','models/io/stft.py','models/io/norm.py','models/io/loss.py'):
        source(path,commit)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TrainModule')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    namespace={'torch':torch}
    exec(compile('from __future__ import annotations\n'+ast.unparse(fn),'<upstream trainer forward>','exec'),namespace)
    other=SpatialSystem(ck['config']).eval()
    other.load_state_dict(ck['state_dict'],strict=True)
    trainer=SimpleNamespace(stft=other.stft,norm=other.norm,arch=other.arch,loss=other.loss,channels=ck['config']['channels'],ref_channel=ck['config']['reference'])
    def trace(net,runner,x):
        saved={}
        def hook(key,fn):
            def wrapped(*args,**kw):
                value=fn(*args,**kw)
                v=value[0] if isinstance(value,tuple) else value
                saved.setdefault(key,[]).append(v.detach().clone())
                return value
            return wrapped
        with ExitStack() as ctx:
            for i,layer in enumerate(net.arch.layers):
                for name in ('_fconv','_full','_tsa','_tconvffn','forward'):
                    ctx.enter_context(patch.object(layer,name,hook(f'{i}/{name}',getattr(layer,name))))
            ctx.enter_context(patch.object(net.arch.encoder,'forward',hook('encoder',net.arch.encoder.forward)))
            ctx.enter_context(patch.object(net.arch.decoder,'forward',hook('decoder',net.arch.decoder.forward)))
            y=runner(x);saved['waveform']=[y.detach()]
        return y,saved
    row=read_jsonl('results/metrics/libricss_original_asr_test/inputs.jsonl')[0]
    real,sr=sf.read(row['path'],frames=8192,always_2d=True,dtype='float32')
    out={}
    for name,x in [('synthetic',torch.randn(1,7,8192)*.03),('real',torch.from_numpy(real.T.copy())[None])]:
        x=x.requires_grad_()
        y,a=trace(local,local,x)
        z,b=trace(other,lambda q:namespace['forward'](trainer,q)[0],x)
        assert a.keys()==b.keys()
        deltas={k:[float((u-v).abs().max()) for u,v in zip(a[k],b[k],strict=True)] for k in a}
        dy=torch.autograd.grad(y.square().mean(),x)[0];dz=torch.autograd.grad(z.square().mean(),x)[0]
        out[name]=dict(max_abs=deltas,input_gradient_max_abs=float((dy-dz).abs().max()))
        assert max(v for values in deltas.values() for v in values)==0 and torch.equal(dy,dz)
    # PIT SA-SDR uses one common energy ratio over both speakers. A quiet target
    # is valid when the other target provides energy.
    est=torch.randn(1,2,256,dtype=torch.float64,requires_grad=True)
    target=est.detach().flip(1)*.7+torch.randn_like(est)*.09
    published,_,_=local.loss(est,target,reorder=False)
    eps=torch.finfo(est.dtype).eps
    manual=min((-10*torch.log10((target.square().sum()+eps)/((est-t).square().sum()+eps))
                for t in (target,target.flip(1))),key=lambda v:v.detach().item())
    ga=torch.autograd.grad(published,est)[0];gb=torch.autograd.grad(manual,est)[0]
    out['training_loss']=dict(pit_value_abs=abs((published-manual).item()),gradient_max_abs=float((ga-gb).abs().max()))
    assert max(out['training_loss'].values())<1e-10
    OUT.write_text(json.dumps(dict(commit=commit,weight=digest(WEIGHTS[10000]),audio=digest(row['path']),measured=out),indent=2))
if __name__=='__main__':main()
