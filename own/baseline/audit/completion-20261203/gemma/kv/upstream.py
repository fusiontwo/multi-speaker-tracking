"""Compare all 15 consumer modules to unmodified upstream in another installation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np
from inventory import tensor,snap
def run(side):
    if side.startswith('local'):
        sys.path.insert(0,str(HERE.parents[3]/'.artifacts/env/gemma-e4b-vision-overlay'))
    import torch
    import transformers
    from transformers import Gemma3nTextConfig
    from transformers.models.gemma3n import modeling_gemma3n as mg
    assert transformers.__version__==('4.55.0' if side.startswith('local') else '5.18.0')
    if side=='local-matched-norm':
        def upstream_rms(self,x):
            return x*torch.pow(x.pow(2).mean(-1,keepdim=True)+self.eps,-.5)
        mg.Gemma3nRMSNorm._norm=upstream_rms
    torch.set_num_threads(2)
    cfg=Gemma3nTextConfig.from_pretrained(str(snap),local_files_only=True)
    cfg._attn_implementation='eager'
    def load(i):
        m=mg.Gemma3nTextAttention(cfg,i).eval()
        for k,v in m.state_dict().items():
            with torch.no_grad():
                v.copy_(torch.from_numpy(np.array(tensor(f'model.language_model.layers.{i}.self_attn.'+k))).view(torch.bfloat16))
        return m
    g1=json.loads((HERE.parent/'g1.json').read_bytes())
    ids=g1['prompt_ids'][:16]
    words=torch.from_numpy(np.array(tensor('model.language_model.embed_tokens.weight')[ids])).view(torch.bfloat16).float()
    def pair(consumer):
        c=load(consumer); donor=c.kv_shared_layer_index;p=load(donor)
        x=words[:8][None].clone().requires_grad_();y=words[8:16][None].clone().requires_grad_()
        pos=torch.arange(8)
        phase=torch.outer(pos.float(),10000**(-torch.arange(0,cfg.head_dim,2).float()/cfg.head_dim)).repeat(1,2)[None]
        mask=torch.where(pos[:,None]>=pos[None,:],0.,-float('inf'))[None,None]
        kwargs=dict(position_embeddings=(phase.cos(),phase.sin()),attention_mask=mask)
        if side.startswith('local'):
            from sharing import install
            tm=torch.nn.Module()
            tm.layers=[SimpleNamespace(self_attn=SimpleNamespace(layer_idx=i,is_kv_shared_layer=False)) for i in range(cfg.num_hidden_layers)]
            for i,m in ((donor,p),(consumer,c)):tm.layers[i]=SimpleNamespace(self_attn=m)
            install(tm)
        else:
            kwargs['shared_kv_states']={}
        p(x,**kwargs)
        z=c(y,**kwargs)[0]
        loss=z.square().sum()
        dx,dy=torch.autograd.grad(loss,(x,y))
        return np.stack([v.detach().numpy() for v in (z,dx,dy)]),donor
    measures={}; sources=[]
    for i in range(cfg.num_hidden_layers-cfg.num_kv_shared_layers,cfg.num_hidden_layers):
        measures[str(i)],donor=pair(i)
        sources.append(donor)
    path=HERE/f'{side}-15.npz'
    np.savez(path,**measures)
    return dict(donors=sources,torch=torch.__version__,transformers=transformers.__version__,
        source_sha256=hashlib.sha256(Path(mg.__file__).read_bytes()).hexdigest(),
        inputs_sha256=hashlib.sha256(words.numpy()).hexdigest(),
        outputs_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def verify(local='local'):
    meta={side:json.loads((HERE/f'{side}-15.json').read_bytes()) for side in ('upstream',local)}
    a,b=[np.load(HERE/f'{k}-15.npz') for k in ('upstream',local)]
    assert meta[local]['inputs_sha256']==meta['upstream']['inputs_sha256'] and meta[local]['donors']==meta['upstream']['donors']
    assert set(a.files)==set(b.files)==set(map(str,range(20,35)))
    errors={};outside={}
    for k in a.files:
        ref,actual=a[k],b[k]
        outside[k]=(~np.isclose(actual,ref,rtol=2e-4,atol=5e-5)).sum(axis=(1,2,3)).tolist()
        errors[k]=np.max(np.abs(actual-ref),axis=(1,2,3)).tolist()
    return dict(compared_layers=15,passed=not any(any(counts) for counts in outside.values()),outside_tolerance=outside,metrics=['output','donor_hidden_gradient','consumer_hidden_gradient'],max_abs_errors=errors,runners=meta)
if __name__=='__main__':
    tool=argparse.ArgumentParser();tool.add_argument('side',choices=['local','local-matched-norm','upstream','verify','verify-matched-norm'])
    side=tool.parse_args().side
    d=verify(side.replace('verify','local')) if side.startswith('verify') else run(side)
    p=HERE/(side+'-15.json');tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
    print(side,d.get('passed',d.get('transformers')))
