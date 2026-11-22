"""Train EEND-TA on verified simulated mixtures using the cited Noam pretraining schedule."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist

from evaluation.io import digest,read_jsonl
from .data import FeatureConfig,features,targets
from .losses import components,hungarian_match,objective
from .model import EEND,ModelConfig


def rate(step,dim,warmup,scale):
    if step<1 or warmup<1 or dim<1 or scale<=0:raise ValueError('Invalid Noam schedule')
    return scale*dim**-.5*min(step**-.5,step*warmup**-1.5)


def sample(src,scene,generator,frontend):
    folder=src/scene['scene']
    path=folder/(scene['scene']+'.wav')
    start=int(generator.integers(max(scene['samples']-220*16000+1,1)))
    with sf.SoundFile(path) as f:
        if len(f)!=scene['samples'] or f.samplerate!=16000 or f.channels!=1:raise ValueError('Inconsistent native speech metadata')
        f.seek(start);x=f.read(220*16000,dtype='float32',always_2d=True)
    frames=features(x,16000,frontend)
    turns=[dict(speaker=r['speaker'],start=r['render_start']/16000,end=r['render_end']/16000)
           for r in read_jsonl(folder/'source_segments.jsonl')]
    y,ids=targets(turns,len(frames),offset=start/16000)
    if not 1<=y.shape[1]<=8:raise ValueError('Unsupported active speaker count in original crop')
    return frames,y,dict(scene=scene['scene'],start_sample=start,frames=len(frames),speakers=ids)


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('baselines/beyond_der/train_baseline_config.json'))
    p.add_argument('--profile',choices=['paper_budget','pilot'],required=True)
    p.add_argument('--steps',type=int,default=2500000);p.add_argument('--global-batch',type=int,default=256)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--noam-scale',type=float,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--save-every',type=int,default=1000)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'));local=int(os.environ.get('LOCAL_RANK','0'))
    if min(a.steps,a.global_batch,a.save_every,a.noam_scale)<=0 or a.global_batch%world:raise ValueError('Invalid budget or replicas')
    if a.device=='cuda':torch.cuda.set_device(local)
    if world>1:dist.init_process_group('nccl' if a.device=='cuda' else 'gloo')
    where=torch.device(a.device,local) if a.device=='cuda' else torch.device('cpu')
    torch.set_num_threads(3);torch.manual_seed(a.seed)
    src=a.corpus;complete=json.loads((src/'complete.json').read_text())
    roster=read_jsonl(src/'scenes.jsonl')
    if complete['index_sha256']!=digest(src/'scenes.jsonl') or len({s['scene'] for s in roster})!=len(roster):
        raise ValueError('Invalid native source manifest')
    if a.profile=='paper_budget':
        if (a.steps,a.global_batch)!=(2500000,256) or any(sum(s['speakers']==n for s in roster)!=100000 for n in range(1,9)):
            raise ValueError('Paper budget requires 2.5M steps, batch 256 and 100,000 source recordings per roster')
    cfg=json.loads(a.config.read_text());model_cfg=ModelConfig(**cfg['model']);front=FeatureConfig(**cfg['features'])
    if model_cfg.attractor!='ta':raise ValueError('Shared backbone pretraining uses EEND-TA')
    model=EEND(model_cfg).to(where)
    optimizer=torch.optim.Adam(model.parameters(),lr=1.)
    protocol=dict(seed=a.seed,world=world,profile=a.profile,steps=a.steps,global_batch=a.global_batch,
        local_batch=a.global_batch//world,Noam_scale=a.noam_scale,warmup_steps=100000,device=a.device,
        source=digest(src/'scenes.jsonl'),source_protocol=digest(src/'protocol.json'),model_config=asdict(model_cfg),
        features=asdict(front),simulator_receipt=digest(src/'complete.json'),code_sha256=digest(__file__),
        choices='Adam default betas, fp32 optimizer/master with bf16 enabled for model operators. Standard Noam form and explicit scale. Decoupled PIT matched within active reference count, existence weight 0.1. Random crops at 220s, shorter audio retains native length. Process equal-length inputs together on each replica with local BatchNorm and exact local-example loss weights. Average gradients across replicas. Source pool and hidden author choices preclude claiming author weights.',
        use_for_local_test='A pilot from eight source-derived recordings cannot establish convergence or original pretraining completion.')
    lock=a.output/'protocol.json';latest=a.output/'latest.pt';hist=a.output/'steps.jsonl'
    a.output.mkdir(parents=True,exist_ok=True)
    if rank==0:
        if lock.exists() and json.loads(lock.read_text())!=json.loads(json.dumps(protocol)):raise ValueError('Pretraining protocol changed')
        lock.write_text(json.dumps(protocol,indent=2)+'\n')
    if world>1:dist.barrier()
    start=0
    if a.resume:
        ck=torch.load(latest,map_location=where,weights_only=True)
        if ck['protocol_sha256']!=digest(lock):raise ValueError('Cannot resume from another pretraining run')
        model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer_state']);start=ck['training_steps']
        if rank==0 and hist.exists():
            stable=[s for s in read_jsonl(hist) if s['step']<=start]
            tmp=hist.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(s)+'\n' for s in stable));tmp.replace(hist)
    elif latest.exists() or hist.exists():raise FileExistsError('Use --resume on an existing training run')
    model.train();verified=set()
    for step in range(start+1,a.steps+1):
        gen=np.random.default_rng(np.random.SeedSequence([a.seed,step,rank]))
        torch.manual_seed(int(gen.integers(2**31)))
        buckets=defaultdict(list);draws=[]
        local_batch=a.global_batch//world
        for idx in gen.integers(len(roster),size=local_batch):
            scene=roster[int(idx)]
            if scene['scene'] not in verified:
                base=src/scene['scene']
                if digest(base/(scene['scene']+'.wav'))!=scene['wav_sha256'] or digest(base/'source_segments.jsonl')!=scene['source_segments_sha256']:
                    raise ValueError('Changed simulator waveform or original frame labels')
                verified.add(scene['scene'])
            x,y,desc=sample(src,scene,gen,front);buckets[len(x)].append((x,y));draws.append(desc)
        lr=rate(step,model_cfg.dim,100000,a.noam_scale)
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        total=torch.zeros((),device=where)
        for items in buckets.values():
            x=torch.stack([i[0] for i in items]).to(where)
            with torch.autocast(a.device,dtype=torch.bfloat16):out=model(x)
            losses=[]
            for i,(_,y) in enumerate(items):
                y=y.to(where)
                a_logit=out['activity_logits'][i].float();e_logit=out['existence_logits'][i].float()
                matches=hungarian_match(a_logit,y,list(range(y.shape[1])))
                part=components(a_logit,e_logit,y,matches,alpha=1.,beta=1.,reduction='duration',empty_weight=.1)
                losses.append(objective(part,'baseline',existence_weight=.1,gated_weight=.5))
            loss=torch.stack(losses).sum()/local_batch
            loss.backward();total+=loss.detach()
        if world>1:
            for param in model.parameters():
                if param.grad is not None:dist.all_reduce(param.grad);param.grad.div_(world)
            dist.all_reduce(total);total.div_(world)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
        optimizer.step()
        if rank==0:
            record=dict(step=step,loss=float(total),gradient_norm=float(norm),lr=lr,rank0_draws=draws)
            with hist.open('a') as f:f.write(json.dumps(record)+'\n')
            if step==1 or step%a.save_every==0 or step==a.steps:
                state=dict(format='beyond_der_reimplementation_v1',state_dict=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),training_steps=step,model_config=model.configuration(),
                    feature_config=asdict(front),profile='simulated_pretraining_'+a.profile,
                    training_settings=dict(objective='baseline',reduction='duration',Noam_scale=a.noam_scale,warmup=100000),
                    protocol_sha256=digest(lock),training_provenance=dict(original_pretraining_completed=False,
                        profile=a.profile,source_manifest_sha256=protocol['source']))
                temp=latest.with_suffix('.writing');torch.save(state,temp);temp.replace(latest)
                print(step,float(total),float(norm),lr,flush=True)
    if world>1:dist.barrier()
    if rank==0:
        from .run import load_checkpoint
        evaluated, _, _ = load_checkpoint(latest,'cpu')
        if any(not torch.equal(p.detach().cpu(),q) for p,q in zip(model.parameters(),evaluated.parameters())):
            raise ValueError('Public inference loader changed model parameters')
        (a.output/'completion.json').write_text(json.dumps(dict(inference_loader_strict_parity=True,steps_completed=a.steps,global_batch=a.global_batch,
            profile=a.profile,checkpoint_sha256=digest(latest),protocol_sha256=digest(lock),
            source_corpus_recordings=len(roster),original_paper_reproduction=False),indent=2)+'\n')
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
