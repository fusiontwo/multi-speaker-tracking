"""Paper-duration T1-first Gemma SFT with dry speech and aligned frozen spatial features."""
import hashlib
import json
from collections import Counter
from difflib import SequenceMatcher
import subprocess
import os
from pathlib import Path
import random
import signal
import queue  # Bind the standard library before adding archived experiment paths.
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'followup-20261205'))
import gemma_audio_stage as staging
from counterfactual_train import G, actual, data, install, spatial_error
import pllm_model as M
import pllm_train as T
import pllm_specs as specs

OUT = HERE/'gemma'
stop = False

def interrupt(*_):
    global stop
    stop = True


def repair_training_questions(store):
    repaired = {}
    for sid, scene in store.scenes.items():
        for qi, original in enumerate(scene['qa']):
            question = data.C.unique_training_question(scene,original)
            if question is not original:
                scene['qa'][qi] = question
                repaired[(sid,qi)] = [original,question]
    return repaired


def complete_training_pools(store):
    """Bind extra Appendix-D QA pairs to existing physical training scenes."""
    if store.split != 'train':
        raise ValueError('Curriculum completion requires the training split')
    stages = T.make_plan(1.)['stages']
    pools = T.pools(store)
    rng = np.random.default_rng(T.SEED)
    additions = {}
    for task in ('T2', 'T4'):
        needed = max(stage['paper_samples'].get(task, 0) for stage in stages) - len(pools[task])
        if needed <= 0:
            continue
        # Prefer recordings that have never been queried for this task. A second
        # T4 question must select a different answer and use a different cue.
        ids = list(store.scenes)
        rng.shuffle(ids)
        queried = {sid for sid, _ in pools[task]}
        ids.sort(key=lambda sid: sid in queried)
        added = 0
        for sid in ids:
            scene = store.scenes[sid]
            if len(scene['sources']) != 2:
                continue
            old = [q for q in scene['qa'] if q['task'] == task]
            present = specs.present(scene)
            if task == 'T2':
                if old or not present:
                    continue
                cats = [c for c in specs.C.PROMPTS['T2']['user'] if c.startswith('Single') == (len(present) == 1)]
                question = None
                for cat in rng.permutation(cats):
                    question = specs.t2_question(rng,scene,str(cat),added%2 == 0)
                    if question is not None:
                        break
                if question is None:
                    continue
            else:
                if old and not present:
                    continue
                for _ in range(32):
                    question = specs.t4_question(rng,scene)
                    if all(question['category'] != q['category'] and question['answer'] != q['answer'] for q in old):
                        break
                else:
                    continue
            key = (sid,len(scene['qa']))
            scene['qa'].append(question)
            additions[key] = question
            added += 1
            if added == needed:
                break
        if added != needed:
            raise ValueError(f'{task}: could only bind {added}/{needed} new training questions')
    return additions


def sampler(store):
    rng=random.Random(T.SEED)
    pools=T.pools(store)
    plan=T.make_plan(1.)
    stages=[]
    for st in plan['stages']:
        cohort={t:rng.sample(pools[t],n) for t,n in st['paper_samples'].items()}
        size=st['steps']*8
        counts={t:int(size*st['share'][t]) for t in cohort}
        for t in sorted(cohort,key=lambda t:size*st['share'][t]-counts[t],reverse=True)[:size-sum(counts.values())]:
            counts[t]+=1
        schedule=[]
        for t,p in cohort.items():
            draws=[]
            while len(draws)<counts[t]:
                draws.extend(rng.sample(p,len(p)))
            schedule+=draws[:counts[t]]
        rng.shuffle(schedule)
        stages.append(schedule)
    return stages


sys.path.insert(0,str(HERE))
from lease import lease_end,room_for_checkpoint
from gemma_journal import reconcile

def run():
    process_start=time.time()
    deadline=lease_end()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.90)
    random.seed(T.SEED)
    np.random.seed(T.SEED)
    torch.manual_seed(T.SEED)
    dev=torch.device('cuda')
    base,tok,fe,ids=staging.load_backbone(str(actual.SNAP),'cuda',True,host_comparison_dir=OUT/'audio-host')
    base.model.vision_tower.to('cpu')
    torch.cuda.empty_cache()
    base.eval()
    fusion=G.SpatialGemma3n(base,lora=True)
    lm=base.model.language_model
    install(lm)
    fusion.proj.cuda()
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    lora={k:p for k,p in lm.named_parameters() if p.requires_grad}
    groups=[list(lora.values()),list(fusion.proj.parameters())]
    params=groups[0]+groups[1]
    for p in params:
        p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=4e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    train=M.Store('train')
    repaired_questions = repair_training_questions(train)
    repair_digest = hashlib.sha256(json.dumps(sorted(repaired_questions.items()),sort_keys=True).encode()).hexdigest()
    additions = complete_training_pools(train)
    pool_digest = hashlib.sha256(json.dumps(sorted(additions.items()),sort_keys=True).encode()).hexdigest()
    val=M.Store('val')
    stages=sampler(train)
    roster=json.loads((data.HERE/'counterfactual-roster.json').read_bytes())['groups']
    train_contrasts=json.loads((HERE/'gemma-pairs/roster.json').read_bytes())
    history=[]
    decode_replay = os.environ.get('GEMMA_REPLAY_1071_DECODE') == '1'
    final_local = os.environ.get("GEMMA_SCORE_LOCAL_11000")=="1"
    ck = OUT/'resume.pt'
    if decode_replay or final_local:
        ck = OUT/'checkpoints'/('t1-first-01071.pt' if decode_replay else 't1-first-11000.pt')
    if not ck.exists() and (OUT/'commits.jsonl').is_file():
        raise FileNotFoundError(f'Training history exists but the resume checkpoint is missing: {ck}')
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
        step=saved['global_step']
        history=saved['history']
        if (saved['revision']!=actual.REV or saved['next_sample']!=8*step or
                len(history)!=step or set(saved['lora'])!=set(lora)):
            raise ValueError('Checkpoint backbone, adapter or sampler cursor differs')
        examples=[example for stage in stages for example in stage]
        if step*8>len(examples) or any(
                row['step']!=i+1 or list(map(tuple,row['samples']))!=examples[8*i:8*i+8]
                for i,row in enumerate(history)):
            raise ValueError('Checkpoint sample sequence differs from the T1-first curriculum')
        previous_repair = saved.get('t4_training_repair_sha256')
        if previous_repair is None:
            if any(tuple(item) in repaired_questions for row in history for item in row['samples']):
                raise ValueError('Historical checkpoint already trained on an ambiguous T4 question')
        elif previous_repair != repair_digest:
            raise ValueError('T4 training question revision differs from the saved one')
        if saved.get('curriculum_pool_sha256',pool_digest) != pool_digest:
            raise ValueError('Curriculum QA bindings differ from the saved checkpoint')
        moments=saved['opt']['state']
        # Shared KV layers read a donor's projections. Adam never creates
        # moments for their own unused k_proj/v_proj LoRA parameters.
        unused={id(p) for layer in lm.layers if layer.self_attn.is_kv_shared_layer
                for projection in (layer.self_attn.k_proj,layer.self_attn.v_proj)
                for p in projection.parameters() if p.requires_grad}
        flat_ids=[k for group in saved['opt']['param_groups'] for k in group['params']]
        expected={k for k,p in zip(flat_ids,params,strict=True) if id(p) not in unused}
        if set(moments)!=expected or any(
                int(v['step'])!=step or 'exp_avg' not in v or 'exp_avg_sq' not in v
                for v in moments.values()):
            raise ValueError('Incomplete Adam state for the saved T1-first update')
        lm.load_state_dict(saved['lora'],strict=False)
        fusion.proj.load_state_dict(saved['proj'])
        opt.load_state_dict(saved['opt'])
        G._restore_training_rng(saved['rng'],dev)
        if not decode_replay and not final_local:
            reconcile(OUT/'commits.jsonl', history)
        del saved
    fd=os.open(OUT,os.O_RDONLY|os.O_DIRECTORY)
    def acoustic(store,sid):
        x,m=G.features(fe,store.dry_mono(sid))
        return x.to(dev,base.dtype),m.to(dev)
    def tokens(q,a):
        prompt,answer=G.encode_example(tok,ids,data.C.PROMPTS[q['task']]['system'],q['user'],a)
        return torch.tensor([prompt],device=dev),torch.tensor([answer],device=dev)
    def ce(q,a,inputs,spatial,trace=None,diagnostic=None):
        prompt,answer=tokens(q,a)
        seq=torch.cat((prompt,answer),dim=1)
        positions=torch.arange(prompt.shape[1]-1,seq.shape[1]-1,device=dev)
        def keep(module,args,kw):
            kw['logits_to_keep']=positions
            return args,kw
        with base.register_forward_pre_hook(keep,with_kwargs=True):
            logits=fusion.forward(seq,torch.ones_like(seq),*inputs,spatial).logits[0].float()
        if diagnostic is not None:
            other,values=diagnostic
            _,alternative=tokens(q,other)
            pos=[]
            for op,l,r,_,_ in SequenceMatcher(None,answer[0].tolist(),alternative[0].tolist(),autojunk=False).get_opcodes():
                if op!='equal':pos.extend(range(l,r))
            numeric=torch.zeros(answer.shape[-1],dtype=torch.bool,device=dev)
            numeric[pos]=True
            token_loss=torch.nn.functional.cross_entropy(logits.detach(),answer[0],reduction='none')
            values.append(dict(changed_tokens=len(pos),ce_changed=float(token_loss[numeric].mean()) if pos else None,
                               ce_unchanged=float(token_loss[~numeric].mean())))
        if trace is None:return torch.nn.functional.cross_entropy(logits,answer[0])
        losses=torch.nn.functional.cross_entropy(logits,answer[0],reduction='none')
        trace.append((answer[0].tolist(),-losses))
        return losses.mean()
    def generate_reply(prompt,sp,acoustic_input,limit=160,save_ids=False):
        fusion._spatial=(prompt==G.SPATIAL_PH,fusion.proj(sp).flatten(0,1))
        try:
            pred=base.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),input_features=acoustic_input[0],
                input_features_mask=acoustic_input[1],max_new_tokens=limit,do_sample=False,eos_token_id=ids['eot'],pad_token_id=0)
        finally:
            fusion._spatial=None
        out_ids=pred[0,prompt.shape[1]:].tolist()
        reply = dict(text=tok.decode(out_ids,skip_special_tokens=True),ended=out_ids[-1]==ids['eot'])
        if save_ids:
            reply['ids'] = out_ids
        return reply

    @torch.inference_mode()
    def score_tasks(step, dry_mono):
        from paired_verdict import pair
        base.eval()
        fusion.proj.eval()
        folder=OUT/(f'tasks-dry-{step}' if dry_mono else f'tasks-{step}')
        folder.mkdir(exist_ok=True)
        for task in ('T1','T2','T3','T4'):
            for row in roster['val'][task]:
                sid=row['id']
                out=folder/(task+'-'+sid+'.json')
                if out.exists():continue
                tick=time.monotonic()
                q=val.scenes[sid]['qa'][row['qi']]
                ans=row['answers']
                with np.load(data.OUT/(sid+'.npz')) as z:
                    if not dry_mono:
                        mono=z['mono'].astype('f4')*np.float32(10**.5)
                    x=[torch.from_numpy(z[k].astype('f4'))[None].cuda() for k in ('native','rotated')]
                if dry_mono:
                    acoustic_input=acoustic(val,sid)
                else:
                    f,mask=G.features(fe,mono)
                    acoustic_input=(f.to(dev,base.dtype),mask.to(dev))
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    matrix=[[-float(ce(q,a,acoustic_input,sp)) for a in ans] for sp in x]
                    prompt,_=tokens(q,ans[0])
                    tf_time=time.monotonic()-tick
                    generations=[generate_reply(prompt,sp,acoustic_input) for sp in x]
                result=pair(task,*[dict(reference=a,prediction=g['text']) for a,g in zip(ans,generations)])
                data.seal(out,dict(task=task,step=step,split='development',id=sid,reference=ans,
                    input='original dry mono' if dry_mono else 'channel mean of reverberant scene, +10 dB',logp=matrix,
                    teacher_correct=matrix[0][0]>matrix[0][1] and matrix[1][1]>matrix[1][0],
                    generated=generations,free_pair=result,teacher_seconds=tf_time,total_seconds=time.monotonic()-tick))
    def terminal_tasks(step):
        if step in (3500,5000,8000):
            from gemma_t1_controls import archive_checkpoint
            assert history[-1]['step'] == step
            archive_checkpoint(ck, step)
        score_tasks(step, dry_mono=False)
        score_tasks(step, dry_mono=True)
        if step in (1071,2000,11000):
            from gemma_t1_controls import evaluate as evaluate_t1_controls, opposite_bearings
            evaluate_t1_controls(data.C,data.seal,val,ck,step,fusion,acoustic,tokens,generate_reply,
                                 {row['id'] for row in roster['val']['T1']})
            opposite_bearings(data.C,data.seal,val,ck,step,acoustic,tokens,generate_reply)
        if step in (5000,8000,11000):
            sys.path.insert(0, str(HERE.parent/'sprint-20261208'))
            from gemma_full_development import evaluate as evaluate_full_development
            rng = G._training_rng(dev)
            try:
                evaluate_full_development(val, step, ck, fusion, acoustic, tokens, generate_reply,
                                          data.seal, lambda: stop)
            finally:
                G._restore_training_rng(rng, dev)
        if step in (8000,11000):
            sys.path.insert(0, str(HERE.parent/'sprint-20261208'))
            from gemma_source_exchange import evaluate as evaluate_exchange
            rng = G._training_rng(dev)
            try:
                evaluate_exchange(val, step, ck, acoustic, tokens, generate_reply, data.seal, lambda: stop,
                                  fe, base.config.audio_config)
            finally:
                G._restore_training_rng(rng, dev)
        if step in (2000,11000):
            from paired_g3_eval import score_checkpoint
            immutable = OUT/'checkpoints'/f't1-first-{step:05d}.pt'
            with immutable.open('rb') as stream:
                checkpoint_hash=hashlib.file_digest(stream,'sha256').hexdigest()
            folder = OUT/f'original-g3-{step}'
            if not (folder/'g3-verdict.json').exists():
                score_checkpoint(G,base,tok,fe,ids,fusion,checkpoint_hash,folder,
                                 {"step":step,"training":"local T1-first"}, "cuda")

    @torch.inference_mode()
    def evaluate(step,generate):
        directory=OUT/'matched-dev'
        directory.mkdir(exist_ok=True)
        dest=directory/f'dev-{step:05}.json'
        if dest.exists():
            return
        base.eval()
        fusion.proj.eval()
        rows=[]
        tick=time.monotonic()
        assert history[-1]['step'] == step
        checkpoint_hash = data.digest(ck)
        mode = 'generate' if generate else 'teacher'
        cache = data.C.OUT/'gemma-runs/matched-dev-rows'/f'{step:05d}-{mode}'
        cache.mkdir(parents=True, exist_ok=True)
        previous_seconds = 0.
        workers = []
        for split,store in [('val',val),('train',train)]:
            entries=roster[split]['T1'][:4] if split=='val' else train_contrasts
            for entry in entries:
                if split=='train':
                    if entry['first_update']>step:continue
                    assert any((entry['id'],entry['qi']) in [tuple(item) for item in batch['samples']] for batch in history[:step])
                sid=entry['id']
                q=store.scenes[sid]['qa'][entry['qi']]
                ans=entry['answers']
                directory=data.OUT if split=='val' else HERE/'gemma-pairs'
                features = directory/(sid+'.npz')
                stored=store.spatial(sid)[None]
                acoustic_input=acoustic(store,sid)
                # Bind the exact paired render, original embedding and mono features
                # before reusing a row completed in an earlier GPU window.
                binding = dict(checkpoint=checkpoint_hash, step=step, split=split, id=sid,
                    qa=entry['qi'], question=q, answers=ans, generate=generate,
                    render_sha256=data.digest(features),
                    input_sha256=[hashlib.sha256(v.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
                                  for v in (stored,*acoustic_input)])
                key = hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
                row_file = cache/f'{split}-{sid}-{entry["qi"]}-{key}.json'
                if row_file.exists():
                    saved_row = json.loads(row_file.read_bytes())
                    if saved_row['binding'] != binding:
                        raise ValueError(f'Matched Gemma development input or checkpoint differs at {row_file}')
                    rows.append(saved_row['row'])
                    previous_seconds += saved_row['seconds']
                    workers.append(saved_row['worker'])
                    continue
                start_row=time.monotonic()
                with np.load(features) as z:
                    x,y=[torch.from_numpy(z[k].astype('f4')).unsqueeze(0).cuda() for k in ('native','rotated')]
                stored=stored.cuda()
                rerender_mae=float(torch.mean((stored-x).abs()))
                results={}
                variable_token_logp={}
                tf_tick=time.monotonic()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    k=store.index[sid]['K']
                    shuffled=x.clone()
                    shuffled[:,:k]=x[:,torch.randperm(k,generator=torch.Generator().manual_seed(171))]
                    for name,sp in [('native',x),('opposite',y),('stored_native',stored),('zero_encoder',torch.zeros_like(x)),('shuffled',shuffled)]:
                        trace=[]
                        results[name]=[-float(ce(q,a,acoustic_input,sp,trace)) for a in ans]
                        matcher=SequenceMatcher(None,trace[0][0],trace[1][0],autojunk=False)
                        pos=[[],[]]
                        for op,l,r,ll,rr in matcher.get_opcodes():
                            if op!='equal':
                                pos[0].extend(range(l,r))
                                pos[1].extend(range(ll,rr))
                        variable_token_logp[name]=[float(v[ii].mean()) if ii else None for (_,v),ii in zip(trace,pos)]
                    with fusion.proj.register_forward_hook(lambda module,args,value: torch.zeros_like(value)):
                        results['zero_projected']=[-float(ce(q,a,acoustic_input,x)) for a in ans]
                    teacher_seconds=time.monotonic()-tf_tick
                    gen_tick=time.monotonic()
                    response=[]
                    if generate:
                        prompt,_=tokens(q,ans[0])
                        for sp in [x,y]:
                            response.append(generate_reply(prompt,sp,acoustic_input))
                row = dict(split=split,id=sid,answer=ans,native_rerender_mae=rerender_mae,logp=results,changed_answer_token_logp=variable_token_logp,teacher_seconds=teacher_seconds,generation_seconds=time.monotonic()-gen_tick,generation=response)
                data.seal(row_file,dict(binding=binding,row=row,seconds=time.monotonic()-start_row,worker=os.getpid()))
                rows.append(row)
                workers.append(os.getpid())
        data.seal(dest,dict(step=step,rows=rows,matched_scene_renders=True,seconds=time.monotonic()-tick+previous_seconds,
                            checkpoint=checkpoint_hash,row_workers=workers))
    if final_local:
        assert len(history)==11000
        proof=json.loads((OUT/'original-g3-11000/g3-verdict.json').read_bytes())
        with ck.open('rb') as stream:
            assert proof['checkpoint']==hashlib.file_digest(stream,'sha256').hexdigest()
        if not proof['all_eight_expected_changes']:
            raise ValueError('Registered Gemma G3 did not establish all eight functional changes')
        sys.path.insert(0,str(HERE.parent/'resolution-20261207'))
        sys.path.insert(0,str(HERE.parent/'sprint-20261208'))
        from gemma_eval_store import load_store
        from gemma_final_scores import evaluate as score_final
        score_final(ck,actual.SNAP,base,tok,ids,lambda mono:G.features(fe,mono),G.encode_example,
                    fusion,G.SPATIAL_PH,lambda split:load_store(M,split))
        os.close(fd)
        return
    if decode_replay:
        from paired_verdict import pair
        sys.path.insert(0,str(HERE.parent/'resolution-20261207'))
        from gemma_decode_limit import evaluate as replay_decoding
        assert len(history)==1071
        replay_decoding(ck,base,fusion.proj,OUT,roster['val'],val,data,acoustic,tokens,
                        lambda mono:G.features(fe,mono),generate_reply,tok,dev,pair)
        os.close(fd)
        return
    with (OUT/'timing.jsonl').open('a') as f:
        print(json.dumps(dict(event='initialization',start=process_start,end=time.time())),file=f)
    endpoint = os.environ.get("GEMMA_EVALUATE_SAVED_STEP")
    if endpoint is not None:
        if not history or len(history) != int(endpoint):
            raise ValueError(f"Requested Gemma checkpoint step {endpoint}, found {len(history)}")
        terminal_tasks(len(history))
        os.close(fd)
        return
    stage_cap = os.environ.get('GEMMA_STOP_AT_STAGE_END')
    if history:
        last=len(history)
        ends=np.cumsum([len(stage)//8 for stage in stages]).tolist()
        if last in (1,8,32) or last%128==0 or last in ends or not (OUT/'matched-dev').exists():
            evaluate(last,last==32 or last%128==0 or last in ends)
        if last in ends or os.environ.get('GEMMA_COMPARE_INPUT_STEP') == str(last):
            terminal_tasks(last)
        if stage_cap is not None and last >= int(stage_cap):
            os.close(fd)
            return
    for stage,examples in enumerate(stages):
        n=len(examples)//8
        origin=sum(len(s)//8 for s in stages[:stage])
        for j in range(max(0,len(history)-origin),n):
            if stop:
                return
            size=ck.stat().st_size if ck.exists() else sum(p.numel()*p.element_size()*3 for p in params)
            if not room_for_checkpoint(OUT,size+1_048_576):
                raise SystemExit(75)
            if history and deadline-time.monotonic()<360:
                final_step=len(history)
                evaluate(final_step,True)
                terminal_tasks(final_step)
                tmp=OUT/'window-finished.pending'
                tmp.write_text(json.dumps(dict(step=final_step,reason='end of current GPU lease',checkpoint=str(ck))))
                tmp.replace(OUT/'window-finished.json')
                raise SystemExit(75)
            step=origin+j+1
            lm.train()
            fusion.proj.train()
            lr=4e-5*(1-j/n)
            opt.param_groups[0]['lr']=lr
            tick=time.monotonic()
            batch=examples[j*8:j*8+8]
            losses=[]
            diagnostics=[]
            probe=(step==33 or step%128==0)
            for sid,qi in batch:
                q=train.scenes[sid]['qa'][qi]
                x=train.spatial(sid)[None].cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pair=data.targets(train.scenes[sid],q) if probe and q['task']=='T1' else None
                    loss=ce(q,q['answer'],acoustic(train,sid),x,diagnostic=(pair[1],diagnostics) if pair else None)
                losses.append(float(loss.detach()))
                (loss/8).backward()
            grad_norms=[float(torch.sqrt(sum(p.grad.detach().float().square().sum() for p in g if p.grad is not None))) for g in groups] if probe else []
            global_norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            # A CPU copy of the trainable tensors leaves room for the 16 GiB backward path.
            before=[[p.detach().to('cpu',copy=True) for p in group] for group in groups] if step in (1,8,32) or step%128==0 else []
            opt.step()
            opt.zero_grad(set_to_none=True)
            assert {int(v['step']) for v in opt.state.values()}=={step}
            delta=[sum(float((p.detach().cpu()-old).square().sum()) for p,old in zip(g,prior))**.5
                   for g,prior in zip(groups,before)]
            task_counts = dict(Counter(train.scenes[sid]['qa'][qi]['task'] for sid, qi in batch))
            history.append(dict(step=step,stage=stage+1,lr=lr,loss=losses,samples=batch,task_counts=task_counts,
                                lora_projector_delta=delta,lora_projector_preclip_l2=grad_norms,preclip=global_norm,answer_token_diagnostics=diagnostics,seconds=time.monotonic()-tick))
            tick=time.monotonic()
            G._save_training_checkpoint(ck,dict(revision=actual.REV,t4_training_repair_sha256=repair_digest,
                curriculum_pool_sha256=pool_digest,global_step=step,next_sample=step*8,
                lora={k:p.detach() for k,p in lora.items()},proj=fusion.proj.state_dict(),
                opt=opt.state_dict(),rng=G._training_rng(dev),history=history),fd)
            with (OUT/'commits.jsonl').open('a') as log:
                print(json.dumps(dict(step=step,at=time.time(),train=history[-1]['seconds'],save=time.monotonic()-tick,
                                      ce=float(np.mean(losses)),task_counts=task_counts)),file=log)
            if step in (1,8,32) or step%128==0 or j+1==n:
                evaluate(step,step==32 or step%128==0 or j+1==n)
            if j+1==n:
                terminal_tasks(step)
                if stage_cap==str(step):
                    os.close(fd)
                    return
            if step==32 and not (HERE/'phase/carry/cursor.json').exists():
                data.seal(OUT/'initial-tranche.json',dict(updates=32,checkpoint=str(ck)))
                return
    terminal_tasks(len(history))
    os.close(fd)

if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupt)
    run()
