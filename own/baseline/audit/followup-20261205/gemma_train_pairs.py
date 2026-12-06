"""Distinguish training-set spatial conditioning from transfer to the fixed development roster."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

here=Path(__file__).resolve().parent
source=here.parent/'completion-20261203/gemma'
sys.path.insert(0,str(source))
from counterfactual_train import G,actual,install,data

def run():
    result=json.loads((source/'counterfactual-result.json').read_bytes())
    if result.get('diagnostic_updates')!=128 or min(n for split in result['results'].values() for n in split.values())>=3:return
    cp=Path(result['resume']);out=here/'gemma-train-pairs';out.mkdir(exist_ok=True)
    plan=json.loads((source/'counterfactual-roster.json').read_bytes())
    index={r['id']:(t,r) for t,rows in plan['groups']['train'].items() for r in rows}
    sampler=json.loads((cp.parent/'sampler.json').read_bytes())
    selected={t:[] for t in data.TASKS}
    for update in sampler:
        for ex in update['batch']:
            t=ex['task'];sid=ex['id']
            if len(selected[t])<4 and sid not in selected[t]:selected[t].append(sid)
    assert all(len(a)==4 for a in selected.values())
    data.seal(out/'selection.json',dict(rule='first four distinct pairs actually presented per task in the saved sampler',ids=selected,checkpoint=result['checkpoint']))
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.90)
    base,tok,fe,ids=G.load_backbone(str(actual.SNAP),'cuda',True)
    base.model.vision_tower.to('cpu');torch.cuda.empty_cache()
    model=G.SpatialGemma3n(base,lora=True)
    lm=base.model.language_model
    install(lm);model.proj.cuda()
    state=torch.load(cp,map_location='cpu',mmap=True,weights_only=False)
    assert len(state['pair_history'])==128
    assert set(state['lora'])=={k for k,p in lm.named_parameters() if p.requires_grad}
    for p in lm.parameters():
        if p.requires_grad:p.data=p.data.float()
    lm.load_state_dict(state['lora'],strict=False); model.proj.load_state_dict(state['proj'])
    parent=json.loads((source/'kv/g3-training.json').read_bytes())
    before=torch.load(parent['checkpoint'],map_location='cpu',mmap=True,weights_only=False)
    def delta(k):
        return sum(float((v.float()-before[k][name].float()).square().sum()) for name,v in state[k].items())**.5
    history=state['pair_history']
    new=[dict(step=row['step'],stage=row['stage'],lr=row['lr'],gradient_norm=row['gradient_norm'],
              train_ce=sum(row['loss'])/len(row['loss']),seconds=row['seconds'])
         for row in history if row['step']>34]
    assert len(new)==99
    data.seal(out/'training-curve.json',dict(rows=new,first_update=35,last_update=133,
              optimizer_updates_per_second=len(new)/sum(row['seconds'] for row in new)))
    data.seal(out/'optimizer.json',dict(global_step=state['pair_history'][-1]['step'],
              adam_steps=sorted({int(s['step']) for s in state['opt']['state'].values()}),
              lora_delta_l2=delta('lora'),projector_delta_l2=delta('proj')))
    del state,before
    base.eval();model.proj.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for task,sids in selected.items():
            for sid in sids:
                dest=out/(sid+'.json')
                if dest.exists():continue
                t,row=index[sid];assert t==task
                with np.load(data.OUT/(sid+'.npz'),allow_pickle=False) as z:
                    f,m=G.features(fe,z['mono'])
                    spatial=[torch.from_numpy(z[k].astype('f4')).unsqueeze(0).cuda() for k in ('native','rotated')]
                f=f.to('cuda',base.dtype);m=m.cuda()
                examples=[G.encode_example(tok,ids,data.C.PROMPTS[t]['system'],row['question'],a) for a in row['answers']]
                assert examples[0][0]==examples[1][0]
                q=torch.tensor([examples[0][0]],device='cuda')
                answers=[torch.tensor(a,device='cuda') for _,a in examples]
                a,b=examples[0][1],examples[1][1]
                ix=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
                result_ce=[];raw_margin=[]
                for direction,x in enumerate(spatial):
                    ce=[]
                    for candidate,answer in enumerate(answers):
                        seq=torch.cat((q,answer[None]),dim=1)
                        pos=torch.arange(q.shape[1]-1,seq.shape[1]-1,device=q.device)
                        def keep(module,args,kwargs):
                            kwargs['logits_to_keep']=pos
                            return args,kwargs
                        before_hook=model.hook_calls
                        with base.register_forward_pre_hook(keep,with_kwargs=True):
                            logits=model.forward(seq,torch.ones_like(seq),f,m,x).logits[0].float()
                        assert model.hook_calls==before_hook+1
                        ce.append(float(torch.nn.functional.cross_entropy(logits,answer)))
                        if candidate==direction:
                            raw_margin.append(float(logits[ix,answers[direction][ix]]-logits[ix,answers[1-direction][ix]]))
                    result_ce.append(ce)
                data.seal(dest,dict(task=t,id=sid,ce=result_ce,same_context_raw_margins=raw_margin,
                          both_prefer_correct=result_ce[0][0]<result_ce[0][1] and result_ce[1][1]<result_ce[1][0],
                          spatial_delta_l2=float((spatial[0]-spatial[1]).norm()),
                          projected_delta_l2=float((model.proj(spatial[0]).float()-model.proj(spatial[1]).float()).norm())))
    data.seal(out/'result.json',{t:sum(json.loads((out/(sid+'.json')).read_bytes())['both_prefer_correct'] for sid in rows) for t,rows in selected.items()})

if __name__=='__main__':run()
