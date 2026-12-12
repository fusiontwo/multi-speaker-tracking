"""Run the real E4B diagnostic, scoring full paired answers and greedy generations."""
from pathlib import Path
import argparse
import json
import os
import random
import sys
import time

import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import counterfactual as data
from paired_verdict import spatial_error
sys.path.insert(0,str(HERE/'t2-learning'))
from learn import G, actual, install


def schedule(roster,stages):
    # Allocate integer paired presentations in proportion to each paper-stage task mixture.
    lengths=(23,17,18,35,35)
    rng=random.Random(120414)
    rows=[]
    for si,(n,stage) in enumerate(zip(lengths,stages,strict=True)):
        shares=stage['share']
        weights={t:4*n*shares[t] for t in data.TASKS}
        counts={t:int(c) for t,c in weights.items()}
        for t in sorted(weights,key=lambda t:weights[t]-counts[t],reverse=True)[:4*n-sum(counts.values())]:counts[t]+=1
        tasks=[t for t in data.TASKS for _ in range(counts[t])]
        rng.shuffle(tasks)
        samples={t:[] for t in data.TASKS}
        for i in range(n):
            batch=[]
            for t in tasks[4*i:4*i+4]:
                if not samples[t]:
                    samples[t]=list(roster['train'][t]);rng.shuffle(samples[t])
                row=samples[t].pop()
                modes=[0,1];rng.shuffle(modes)
                batch.extend([dict(task=t,id=row['id'],mode=mode) for mode in modes])
            rows.append(dict(stage=si+1,stage_step=i+1,lr=4.e-5*(1-i/n),batch=batch))
    assert len(rows)==128 and all(len(r['batch'])==8 for r in rows)
    return rows


def run(device):
    root=data.OUT
    protocol=json.loads((HERE/'counterfactual-inputs.json').read_bytes())
    plan=json.loads((HERE/'counterfactual-roster.json').read_bytes())
    assert protocol['binding']['roster']==data.digest(HERE/'counterfactual-roster.json')
    roster=plan['groups']
    stages=json.loads((HERE/'g3-plan.json').read_bytes())['stages']
    order=schedule(roster,stages)
    destination=root/('training-'+device)
    destination.mkdir(exist_ok=True)
    data.seal(destination/'sampler.json',order)
    reg=json.loads((HERE/'kv/g3-training.json').read_bytes())
    bind=dict(script=data.digest(Path(__file__)),inputs=data.digest(HERE/'counterfactual-inputs.json'),
        sampler=data.digest(destination/'sampler.json'),parent=reg['sha256'],device=device,
        dtype='bf16 backbone, FP32 trainables',ple_cpu=device=='cuda',kv=data.digest(HERE/'kv/sharing.py'))
    data.seal(destination/'binding.json',bind)
    assert data.digest(Path(reg['checkpoint']))==reg['sha256']
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if device=='cuda':
        assert torch.cuda.device_count()==1
        torch.cuda.set_per_process_memory_fraction(.90)
    dev=torch.device(device)
    base,tokenizer,fe,ids=G.load_backbone(str(actual.SNAP),device,device=='cuda')
    if device=='cuda':
        # These examples supply audio and spatial features only.
        base.model.vision_tower.to('cpu')
        torch.cuda.empty_cache()
    base.eval()
    model=G.SpatialGemma3n(base,lora=True)
    model.proj.to(dev)
    lm=base.model.language_model
    install(lm)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    trainables={k:p for k,p in lm.named_parameters() if p.requires_grad}
    params=[*trainables.values(),*model.proj.parameters()]
    for p in params:p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=4e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    cp=destination/'resume.pt'
    old=torch.load(cp if cp.exists() else reg['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    assert trainables.keys()==old['lora'].keys()
    assert not cp.exists() or old['binding']==bind
    lm.load_state_dict(old['lora'],strict=False);model.proj.load_state_dict(old['proj'])
    opt.load_state_dict(old['opt'])
    history=old.get('pair_history',[])
    if cp.exists():G._restore_training_rng(old['rng'],dev)
    else:
        assert old['state']['global_step']==5 and old['revision']==actual.REV
        G._restore_training_rng(old['rng'],torch.device('cpu'))
        if device=='cuda':torch.cuda.manual_seed_all(120414)
    del old
    entries={r['id']:(t,r) for group in roster.values() for t,rows in group.items() for r in rows}
    rec_hash=dict(protocol['bundles']);cache=set()
    def load(sid):
        _,r=entries[sid];p=root/(sid+'.json');bundle=p.with_suffix('.npz')
        if sid not in cache:
            assert data.digest(p)==rec_hash[sid]
            assert json.loads(p.read_bytes())['bundle']==data.digest(bundle)
            cache.add(sid)
        with np.load(bundle,allow_pickle=False) as z:
            f,mask=G.features(fe,z['mono'])
            x=[torch.from_numpy(z[k].astype('f4')).unsqueeze(0).to(dev) for k in ('native','rotated')]
        return f.to(dev,base.dtype),mask.to(dev),x
    def tokens(sid,i):
        t,r=entries[sid]
        prompt,answer=G.encode_example(tokenizer,ids,data.C.PROMPTS[t]['system'],r['question'],r['answers'][i])
        prompt=torch.tensor([prompt],device=dev);answer=torch.tensor([answer],device=dev)
        assert (prompt==G.SPATIAL_PH).sum()==188 and (prompt==base.config.audio_token_id).sum()==188
        return prompt,answer
    def ce(prompt,ans,acoustic,spatial,answer_trace=None):
        seq=torch.cat((prompt,ans),dim=1)
        # The masked prompt supplies context; only these causal positions predict an answer.
        positions=torch.arange(prompt.shape[1]-1,seq.shape[1]-1,device=seq.device)
        def answer_positions(module,args,kwargs):
            kwargs['logits_to_keep']=positions
            return args,kwargs
        before=model.hook_calls
        with base.register_forward_pre_hook(answer_positions,with_kwargs=True):
            out=model.forward(seq,torch.ones_like(seq),*acoustic,spatial)
        logits=out.logits[0].float()
        loss=torch.nn.functional.cross_entropy(logits,ans[0])
        assert model.hook_calls==before+1 and torch.isfinite(loss)
        if answer_trace is not None:
            targets=ans[0]
            assert logits.shape[0]==targets.numel()
            answer_trace.append(dict(token_ids=targets.tolist(), correct_logits=logits.gather(1,targets[:,None])[:,0].float().tolist(),
                                     greedy_ids=logits.argmax(dim=-1).tolist()))
        return loss
    fd=os.open(destination,os.O_RDONLY|os.O_DIRECTORY)
    for i in range(len(history),len(order)):
        if sum(r['seconds'] for r in history)>=24*3600:
            assert cp.is_file() and history[-1]['sample_cursor']==8*i
            data.seal(HERE/'counterfactual-result.json',dict(status='budget-exhausted',
                diagnostic_updates=i,requested_updates=len(order),checkpoint=data.digest(cp),
                resume=str(cp),results=None,official_sft_updates=0))
            os.close(fd)
            return
        entry=order[i]
        if i and entry['stage']!=order[i-1]['stage']:
            point=destination/f'dev-after-stage-{order[i-1]["stage"]}.json'
            if not point.exists():
                base.eval();model.proj.eval()
                panel={}
                with torch.inference_mode(),torch.autocast(device,dtype=torch.bfloat16):
                    for task,rows in roster['val'].items():
                        for row in rows:
                            sid=row['id']
                            f,mask,x=load(sid)
                            prompt,a=tokens(sid,0)
                            prompt2,b=tokens(sid,1)
                            assert torch.equal(prompt,prompt2)
                            panel[sid]=[[-float(ce(prompt,ans,(f,mask),spatial)) for ans in (a,b)] for spatial in x]
                data.seal(point,dict(step=5+i,mean_token_logp=panel,checkpoint=data.digest(cp)))
        lm.train();model.proj.train();started=time.monotonic()
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=entry['lr']
        loss_values=[]
        last=None
        for example in entry['batch']:
            sid=example['id'];mode=example['mode']
            if sid!=last: f,mask,spatial=load(sid);last=sid
            question,answer=tokens(sid,mode)
            with torch.autocast(device,dtype=torch.bfloat16):
                loss=ce(question,answer,(f,mask),spatial[mode])
            loss_values.append(float(loss.detach()));(loss/8).backward()
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        assert norm>0 and all(p.grad is None for p in base.parameters() if not p.requires_grad)
        opt.step();opt.zero_grad(set_to_none=True)
        assert {int(v['step']) for v in opt.state.values()}=={6+i}
        history.append(dict(step=6+i,seconds=time.monotonic()-started,loss=loss_values,gradient_norm=norm,
            stage=entry['stage'],lr=entry['lr'],sample_cursor=8*(i+1)))
        G._save_training_checkpoint(cp,dict(lora={k:p.detach() for k,p in trainables.items()},proj=model.proj.state_dict(),
            opt=opt.state_dict(),rng=G._training_rng(dev),binding=bind,pair_history=history,next_sample=8*len(history)),fd)
        p=destination/'progress.pending'
        p.write_text(json.dumps(dict(last=history[-1],completed=len(history),checkpoint_bytes=cp.stat().st_size)))
        p.replace(destination/'progress.json')
    os.close(fd)
    base.eval();model.proj.eval()
    ck_hash=data.digest(cp)
    results={}
    for split in ('val','test'):
        results[split]={}
        for t,rows in roster[split].items():
            counts=0
            for row in rows:
                sid=row['id'];out=destination/(sid+'-eval.json')
                if out.exists():
                    measured=json.loads(out.read_bytes());assert measured['checkpoint']==ck_hash
                else:
                    f,mask,x=load(sid)
                    outputs=[]
                    ll=[]
                    prompt,ans0=tokens(sid,0)
                    other,ans1=tokens(sid,1)
                    assert torch.equal(prompt,other) and not torch.equal(ans0,ans1)
                    with torch.inference_mode(),torch.autocast(device,dtype=torch.bfloat16):
                        answer_traces=[]
                        for spatial in x:
                            trace=[]
                            ll.append([-float(ce(prompt,a,(f,mask),spatial,trace)) for a in (ans0,ans1)])
                            answer_traces.append(trace)
                            model._spatial=(prompt==G.SPATIAL_PH,model.proj(spatial).reshape(-1,base.config.text_config.hidden_size))
                            before=model.hook_calls
                            try:
                                y=base.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),
                                    input_features=f,input_features_mask=mask,max_new_tokens=1024,do_sample=False,eos_token_id=ids['eot'],pad_token_id=0)
                            finally:model._spatial=None
                            assert model.hook_calls==before+1
                            generated=y[0,prompt.shape[1]:].tolist()
                            outputs.append(dict(tokens=generated,text=tokenizer.decode(generated,skip_special_tokens=True),ended=bool(generated and generated[-1]==ids['eot'])))
                    err=[[spatial_error(t,o['text'],answer) for answer in row['answers']] for o in outputs]
                    gen=all(v is not None for e in err for v in e) and err[0][0]<err[0][1] and err[1][1]<err[1][0]
                    measured=dict(checkpoint=ck_hash,answers=row['answers'],outputs=outputs,mean_token_logp=ll,teacher_forced_answer_logits=answer_traces,
                        spatial_errors=err,generation=gen,teacher=ll[0][0]>ll[0][1] and ll[1][1]>ll[1][0])
                    measured['complete_generations']=all(o['ended'] for o in outputs)
                    if t in ('T1','T3'):
                        measured['parsed']=[{str(k):v for k,v in data.C.parse_fields(o['text']).items()} for o in outputs]
                    data.seal(out,measured)
                counts+=measured['generation'] and measured['teacher'] and measured['complete_generations']
            results[split][t]=counts
    data.seal(HERE/'counterfactual-result.json',dict(results=results,checkpoint=ck_hash,resume=str(cp),
        diagnostic_updates=len(history),original_g3_requires_separate_test=True,official_sft_updates=0))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('device',choices=('cpu','cuda'))
    run(parser.parse_args().device)
