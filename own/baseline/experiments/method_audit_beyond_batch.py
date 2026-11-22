"""Distinguish running BN statistics from the ability of the PIT/attractor graph to fit labels."""
from contextlib import ExitStack
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from baselines.beyond_der.losses import components,hungarian_match,objective
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest
from experiments.method_audit_beyond import OUT,W,prepare,evaluate
from scripts.serial_experiments import save

def batch_stats(model):
    ctx=ExitStack()
    for module in model.modules():
        if isinstance(module,torch.nn.BatchNorm1d):
            def norm(x,bn=module):return F.batch_norm(x,None,None,bn.weight,bn.bias,True,0.,bn.eps)
            ctx.enter_context(patch.object(module,'forward',norm))
    return ctx

def main():
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    _,front,_=load_checkpoint(W['ta'],'cpu');data,_=prepare(front)
    xt=torch.cat([x[None] for x,_ in data])
    for name in W:
        for mode in ['serial','physical']:
            torch.manual_seed(20261123);gen=torch.Generator().manual_seed(20261123)
            model,_,_=load_checkpoint(W[name],'cuda');opt=torch.optim.Adam(model.parameters(),lr=.0002)
            history=[];passed=0;start=time.perf_counter()
            for step in range(361):
                if step%20==0:
                    fixed=evaluate(model,data,name)
                    with batch_stats(model):local=evaluate(model,data,name)
                    history.append(dict(step=step,fixed=fixed,per_record_BN=local))
                    passed=passed+1 if all(r['count']==r['reference'] and r['DER']<=.05 for r in fixed) else 0
                    if passed==2 or step==360:break
                model.train();opt.zero_grad(set_to_none=True)
                if mode=='physical':batch=model(xt,generator=gen)
                losses=[]
                for i,(f,y) in enumerate(data):
                    if mode=='serial':o=model(f[None],generator=gen);idx=0
                    else:o=batch;idx=i
                    l=o['activity_logits'][idx];z=o['existence_logits'][idx]
                    ids=hungarian_match(l,y,list(range(y.shape[1])))
                    parts=components(l,z,y,ids,alpha=2 if name=='ta' else 1,reduction='speaker' if name=='ta' else 'duration')
                    loss=objective(parts,'hybrid' if name=='ta' else 'baseline')/len(data)
                    if mode=='serial':loss.backward()
                    else:losses.append(loss)
                if losses:sum(losses).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            save(OUT/(name+'_'+mode+'_bn.json'),dict(code=digest(__file__),first_protocol=digest(OUT/'protocol.json'),history=history,
                elapsed_s=time.perf_counter()-start,passed=passed==2,steps=step,scope='All settings equal to the three-clip capacity probe. Per-record statistics at evaluation are a diagnostic with no buffer mutation.'))
            print(name,mode,step,[(r['count'],round(r['DER'],3)) for r in fixed],[(r['count'],round(r['DER'],3)) for r in local],flush=True)
if __name__=='__main__':main()
