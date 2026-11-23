"""Minimal before/after against a native PyTorch minibatch, using the original Git snapshot."""
import json
from copy import deepcopy
from pathlib import Path
import subprocess
import torch
from experiments.independent_paths import AUDIT
from baselines.beyond_der.losses import components
from baselines.beyond_der.model import EEND,ModelConfig
from baselines.beyond_der.train import record_loss,loss_from_output,physical_batch_backward

def main():
    torch.set_num_threads(2);torch.manual_seed(24)
    commit='ffc78373f1d2dd3eaa7591e09e547a3837b5437c'
    src=subprocess.check_output(['git','show',commit+':./baselines/beyond_der/losses.py'])
    old={};exec(compile(src,'losses_at_'+commit,'exec'),old)
    a=torch.tensor([[.7,-.8,2.],[.1,.9,-1.]])
    z=torch.tensor([.2,.5,-.7]);y=torch.eye(2)
    try:old['components'](a,z,y,(2,0))
    except IndexError as exc:before=str(exc)
    else:raise ValueError('Historical failure not reproduced')
    value=components(a,z,y,(2,0))['matched']
    assert value==old['components'](a,z,y,[2,0])['matched']
    x=torch.randn(3,61,23)+torch.arange(3)[:,None,None]*2
    ys=[(torch.rand(61,k)>.5).float() for k in (1,2,3)]
    model=EEND(ModelConfig(dropout=0.))
    serial,shared=deepcopy(model),deepcopy(model)
    cfg=dict(alpha=2,reduction='speaker',objective='hybrid',pit_domain='first_reference_count')
    o=model(x)
    f=torch.stack([loss_from_output(model,{k:v[i:i+1] for k,v in o.items()},t,cfg) for i,t in enumerate(ys)]).mean()
    f.backward()
    legacy=0.
    for q,t in zip(x,ys):
        l=record_loss(serial,q,t,cfg,None)/len(ys);l.backward();legacy+=l.item()
    fixed=physical_batch_backward(shared,list(zip(x,ys)),cfg,None)/len(ys)
    def compare(other):
        diffs=[(p.grad-q.grad).abs().max().item() for p,q in zip(model.parameters(),other.parameters()) if p.grad is not None]
        return dict(gradient_max_abs=max(diffs),BN_updates=other.encoder.blocks[0].conv.batch_norm.num_batches_tracked.item(),
                    running_var_max_abs=(other.encoder.blocks[0].conv.batch_norm.running_var-model.encoder.blocks[0].conv.batch_norm.running_var).abs().max().item())
    out=dict(before_source=commit,tuple_before=before,tuple_after=value.item(),list_delta=0.,
          native_loss=f.item(),serial_loss=legacy,physical_loss=fixed,legacy=compare(serial),corrected=compare(shared),
          synthetic_batch=3,clock_frames=61,architecture=model.configuration(),scope='No optimizer step. Dropout disabled to isolate BN.')
    assert out['corrected']['BN_updates']==1 and out['legacy']['BN_updates']==3
    assert abs(fixed-f.item())<1e-5 and out['corrected']['gradient_max_abs']<1e-4
    (AUDIT/'beyond_batch_fix.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
