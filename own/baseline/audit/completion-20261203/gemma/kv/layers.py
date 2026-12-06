"""Regress both real donor types against native cached and directed autograd controls."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parents[3]/'.artifacts/env/gemma-e4b-vision-overlay'))
from inventory import tensor,snap
from sharing import install
from transformers.models.gemma3n import modeling_gemma3n as mg
from transformers import Gemma3nTextConfig
from torch import nn
from torch.utils.checkpoint import checkpoint
import numpy as np
import torch

class Prefill:
    def __init__(self):
        self.layers={}
    def update(self,k,v,i,kwargs):
        self.layers[i]=SimpleNamespace(keys=k,values=v)
        return k,v

def regression(donor,consumer,cfg):
    cfg._attn_implementation='eager'
    def build(i):
        m=mg.Gemma3nTextAttention(cfg,i)
        state={key:torch.from_numpy(np.array(tensor(f'model.language_model.layers.{i}.self_attn.'+key))).view(torch.bfloat16).float() for key in m.state_dict()}
        m.load_state_dict(state,strict=True)
        return m
    p=build(donor); c=build(consumer)
    n=8
    x=torch.randn(1,n,cfg.hidden_size)
    y=torch.randn_like(x)
    pos=torch.arange(n)
    angle=torch.outer(pos.float(),1/(10000**(torch.arange(cfg.head_dim)/cfg.head_dim)))[None]
    emb=(angle.cos(),angle.sin())
    mask=torch.triu(torch.full((1,1,n,n),-1e10),diagonal=1)
    def args(m,z,cache):
        return m(z,emb,mask,past_key_value=cache,cache_position=pos)[0]
    with torch.no_grad():
        cache=Prefill()
        donor_expected=args(p,x,cache)
        cached=args(c,y,cache)
        wrong=args(c,y,None)
    # Use a stand-in container only; all tested attention modules use actual weights.
    class Text(nn.Module):
        pass
    text=Text()
    text.layers=[SimpleNamespace(self_attn=SimpleNamespace(is_kv_shared_layer=False,layer_idx=i)) for i in range(cfg.num_hidden_layers)]
    for i,mod in ((donor,p),(consumer,c)):
        text.layers[i]=SimpleNamespace(self_attn=mod)
    bank=install(text)
    weight=torch.randn_like(y)
    def grad(use_checkpoint):
        p.zero_grad(set_to_none=True);c.zero_grad(set_to_none=True);bank.clear()
        px=x.detach().clone().requires_grad_(True)
        cy=y.detach().clone().requires_grad_(True)
        def call(m,z):
            if use_checkpoint:
                return checkpoint(lambda inp:args(m,inp,None),z,use_reentrant=False)
            return args(m,z,None)
        first=call(p,px)
        result=call(c,cy)
        (result*weight).sum().backward()
        grads=[t.grad.clone() for t in (px,cy,p.k_proj.weight,p.v_proj.weight,c.q_proj.weight,c.o_proj.weight)]
        assert all(torch.isfinite(t).all() and t.norm()>0 for t in grads)
        assert c.v_proj.weight.grad is None and c.k_proj.weight.grad is None
        torch.testing.assert_close(first,donor_expected,rtol=0,atol=0)
        torch.testing.assert_close(result,cached,rtol=0,atol=0)
        assert not torch.equal(result,wrong)
        return grads
    g0=grad(False)
    g1=grad(True)
    for a,b in zip(g0,g1,strict=True):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    # Different implementation: native cached prefill tracks donor gradients through tensor indexing.
    cp=build(donor); cc=build(consumer);cache=Prefill()
    px=x.detach().clone().requires_grad_(True); cy=y.detach().clone().requires_grad_(True)
    args(cp,px,cache)
    ref=args(cc,cy,cache)
    (ref*weight).sum().backward()
    for a,t in zip(g0,(px,cy,cp.k_proj.weight,cp.v_proj.weight,cc.q_proj.weight,cc.o_proj.weight),strict=True):
        torch.testing.assert_close(a,t.grad,atol=0,rtol=0)
    return dict(donor=donor,consumer=consumer,old_vs_cached_max=float((wrong-cached).abs().max()),
                corrected_vs_cached_max=0.,checkpointed_gradient_max_error=0.,tested_gradient_norms=[float(t.norm()) for t in g0])
if __name__=='__main__':
    torch.set_num_threads(2); torch.manual_seed(1203)
    cfg=Gemma3nTextConfig.from_pretrained(str(snap),local_files_only=True)
    result=[regression(i,j,cfg) for i,j in ((18,20),(19,24))]
    p=HERE/'layers.pending';p.write_text(json.dumps(result,indent=2)+'\n');p.replace(HERE/'layers.json')
    print(result)
