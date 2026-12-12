"""Continue the real G3 adapter on fixed, binary T2 physical pairs under the original CE."""
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from prepare import C, GEM, OUT, read, sha, store, h
sys.path.insert(0,str(GEM))
import real_gates as actual
CODE=GEM/'kv/pilot-code'
sys.path.insert(0,str(CODE))
import pllm_gemma3n as G
from sharing import install

def pair_schedule():
    schedule = []
    last_first = {}
    for update in range(8):
        batch = []
        for offset in range(4):
            pair = (update + offset) % 4
            modes = ("native", "rotated") if (pair + update) % 2 == 0 else ("rotated", "native")
            assert last_first.get(pair) != modes[0]
            last_first[pair] = modes[0]
            batch.append((pair, modes))
        assert len({pair for pair, _ in batch}) == 4
        schedule.append(batch)
    return schedule


def evaluate(split, stage, model, S, tokenizer, ids, samples, token_ids, fingerprint):
    predictions=[]
    mode_folder=OUT/stage
    mode_folder.mkdir(exist_ok=True)
    model.eval();S.proj.eval()
    for row in samples:
        results={}
        for condition in ('native','rotated'):
            key=row['id']+'-'+condition
            inputs=row[condition]
            for intervention in ('physical','zero'):
                label=condition+'_'+intervention
                path=mode_folder/(key+'-'+intervention+'.json')
                if path.exists():
                    value=read(path)
                    assert value['fingerprint']==fingerprint and value['expected']==inputs['answer']
                else:
                    with torch.inference_mode():
                        proj=S.proj(inputs['x'][None]).flatten(0,1)
                        if intervention=='zero':proj.zero_()
                        prompt=inputs['prompt'];features,mask=row['acoustic']
                        before=S.hook_calls
                        S._spatial=(prompt==G.SPATIAL_PH,proj)
                        try:
                            generated=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),
                                input_features=features.to(model.dtype),input_features_mask=mask,max_new_tokens=1,
                                do_sample=False,eos_token_id=ids['eot'],pad_token_id=0,return_dict_in_generate=True,output_logits=True)
                        finally:
                            S._spatial=None
                        assert S.hook_calls==before+1 and len(generated.logits)==1
                        logits=generated.logits[0][0].float()
                        token=int(generated.sequences[0,-1])
                        answer=tokenizer.decode([token]).strip().casefold().strip('.,!?')
                        value=dict(fingerprint=fingerprint,expected=inputs['answer'],id=row['id'],split=split,
                            condition=condition,intervention=intervention,greedy_token_id=token,first=answer,
                            yes_logit=float(logits[token_ids['yes']]),no_logit=float(logits[token_ids['no']]),
                            projected_sha256=h(proj.numpy().tobytes()))
                    store(path,value)
                results[label]=value
        def pair_score(intervention):
            rows=[results[k+'_'+intervention] for k in ('native','rotated')]
            return dict(first=all(v['first']==v['expected'] for v in rows),reference_ranking=all(
                (v['yes_logit']-v['no_logit'])*(1 if v['expected']=='yes' else -1)>0 for v in rows))
        a,b=results['native_zero'],results['rotated_zero']
        assert all(a[k]==b[k] for k in ('greedy_token_id','yes_logit','no_logit','projected_sha256'))
        predictions.append(dict(id=row['id'],physical=pair_score('physical'),zero=pair_score('zero'),outputs=results))
    return dict(pairs=predictions,correct=sum(p['physical']['first'] and p['physical']['reference_ranking'] for p in predictions),
                zero_correct=sum(p['zero']['first'] and p['zero']['reference_ranking'] for p in predictions))

def main():
    control=read(HERE/'upstream.json')
    if not control['admitted']:return
    assert control['roster_sha256']==sha(HERE/'roster.json') and control['state']==read(GEM/'spatial-binding.json')['restored_encoder_state']
    roster=read(HERE/'roster.json')
    source=read(GEM/'kv/g3-training.json')
    assert sha(Path(source['checkpoint']))==source['sha256']==roster['parent']
    binding=h(repr([source['sha256'],sha(HERE/'upstream.json'),sha(HERE/'registration.md'),sha(Path(__file__)),
                    sha(CODE/'pllm_gemma3n.py'),sha(CODE/'sharing.py')]).encode())
    final=HERE/'result.json'
    if final.exists():
        assert read(final)['binding']==binding
        return
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model,tokenizer,fe,ids=G.load_backbone(str(actual.SNAP),'cpu',False)
    model.eval()
    S=G.SpatialGemma3n(model,lora=True)
    lm=model.model.language_model;install(lm)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=[p for p in model.parameters() if p.requires_grad]+list(S.proj.parameters())
    for p in params:p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=4e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    checkpoint=OUT/'resume.pt'
    previous=torch.load(checkpoint if checkpoint.exists() else source['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    trainables={k:p for k,p in lm.named_parameters() if p.requires_grad}
    assert trainables.keys()==previous['lora'].keys()
    lm.load_state_dict(previous['lora'],strict=False)
    S.proj.load_state_dict(previous['proj'],strict=True);opt.load_state_dict(previous['opt'])
    updates=previous.get('additional_updates',[])
    if checkpoint.exists():
        assert previous['binding']==binding and len(updates)==previous['next_update']
    else:
        assert previous['state']['global_step']==5 and previous['revision']==actual.REV
    assert {int(v['step']) for v in opt.state.values()}=={5+len(updates)}
    for n,update in enumerate(updates,1):
        assert update['global_step']==5+n
        store(OUT/f'update-{n}.json',update)
    rng=previous['rng'];del previous
    samples={}
    token_ids={}
    for split,rows in control['pairs'].items():
        samples[split]=[]
        for row in rows:
            bundle=OUT/(row['id']+'.npz')
            assert sha(bundle)==row['bundle']
            with np.load(bundle,allow_pickle=False) as data:
                mono=data['mono'];assert h(mono.tobytes())==row['mono']
                sample=dict(id=row['id'],acoustic=G.features(fe,mono))
                for mode in ['native','rotated']:
                    v=row['conditions'][mode];arr=data[mode];assert h(arr.tobytes())==v['spatial_sha256']
                    prompt,answer=G.encode_example(tokenizer,ids,roster['system'],roster['question'],v['answer'])
                    assert len(answer)>=2 and tokenizer.decode([answer[0]]).strip().casefold()==v['answer']
                    assert token_ids.setdefault(v['answer'],answer[0])==answer[0]
                    sample[mode]=dict(x=torch.from_numpy(arr.astype('f4')),answer=v['answer'],
                        prompt=torch.tensor([prompt]),answer_ids=answer)
                assert torch.equal(sample['native']['prompt'],sample['rotated']['prompt'])
                samples[split].append(sample)
    assert len(token_ids)==2 and token_ids['yes']!=token_ids['no']
    before_path=OUT/'parent-answers.json'
    if not updates:
        before=evaluate('train','parent-train',model,S,tokenizer,ids,samples['train'],token_ids,binding+source['sha256'])
        store(before_path,before)
    before=read(before_path)
    G._restore_training_rng(rng,torch.device('cpu'))
    lm.train();S.proj.train()
    start=time.monotonic()
    schedule = pair_schedule()
    for i in range(len(updates),8):
        update_started=time.monotonic()
        lr=4e-5*(1-i/8)
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);losses=[];used=[]
        for pair, modes in schedule[i]:
            item=samples['train'][pair]
            for mode in modes:
                v=item[mode];prompt=v['prompt']
                inp=torch.cat((prompt,torch.tensor([v['answer_ids']])),dim=1)
                labels=inp.clone();labels[:,:prompt.shape[1]]=-100
                f,m=item['acoustic']
                with torch.autocast('cpu',dtype=torch.bfloat16):
                    output=S.forward(inp,torch.ones_like(inp),f.to(model.dtype),m,v['x'][None],labels=labels)
                assert bool(torch.isfinite(output.loss))
                (output.loss/8).backward();losses.append(float(output.loss.detach()));used.append((item['id'],mode))
                del output
        assert len(set(used))==8
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        g=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        assert g>0
        opt.step();opt.zero_grad(set_to_none=True)
        assert {int(v['step']) for v in opt.state.values()}=={6+i}
        updates.append(dict(global_step=6+i,lr=lr,loss=losses,preclip_gradient_norm=g,presentations=used,
                            optimizer_wall_s=time.monotonic()-update_started))
        fd=os.open(OUT,os.O_RDONLY|os.O_DIRECTORY)
        try:
            G._save_training_checkpoint(checkpoint,dict(lora={k:p.detach() for k,p in trainables.items()},
                proj=S.proj.state_dict(),opt=opt.state_dict(),rng=G._training_rng(torch.device('cpu')),
                binding=binding,additional_updates=updates,next_update=i+1),fd)
        finally:os.close(fd)
        store(OUT/f'update-{i+1}.json',updates[-1])
    digest=sha(checkpoint)
    scores={split:evaluate(split,'endpoint-'+split,model,S,tokenizer,ids,rows,token_ids,binding+digest) for split,rows in samples.items()}
    pass_t2=scores['train']['correct']>=3 and scores['val']['correct']>=3 and scores['train']['correct']>before['correct']
    assert not any(d['zero_correct'] for d in scores.values())
    store(final,dict(binding=binding,initial_train=before['correct'],endpoint=scores,updates=updates,parent=source['sha256'],
        checkpoint=str(checkpoint),sha256=digest,task_learning=pass_t2,official_sft_metrics=0,
        training_examples_per_hour=64*3600/sum(v['optimizer_wall_s'] for v in updates),
        last_process_training_and_eval_s=time.monotonic()-start))

if __name__=='__main__':
    main()
