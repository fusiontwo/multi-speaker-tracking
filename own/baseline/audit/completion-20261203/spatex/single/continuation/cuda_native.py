"""Matched CUDA continuation using the original single-target minibatch and objective."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as study
sys.path.insert(0,str(HERE.parent))
import functional as fun
c=study.c
OUT=study.OUT.parent/'native-cuda'
N=512
B=8


def source(arm):
    if arm=='original':
        return study.check.dataset
    base=study.training_route.prepare()
    path=base/study.training_route.DATA
    spec=importlib.util.spec_from_file_location('verified_radial_dataset',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluation(model,arm,binding):
    meta=c.read(c.PARENT/'preflight.json')
    groups={key:fun.scene_table(phase,meta) for key,phase in [('historical','gate'),('validation','validation')]}
    info=c.read(HERE.parent/'fresh-inputs.json')
    assert info['thresholds']==dict(joint=12,quiet=12,n=16)
    groups['fresh']=[]
    for r in info['rows']:
        scene=c.get_pt(Path(r['path']),r['sha256'])
        scene['enrollments']=(scene['batch']['enrollment'],None)
        groups['fresh'].append(scene)
    panels={}
    for key,scenes in groups.items():
        path=OUT/arm/(key+'.json')
        if path.exists():
            record=c.read(path)
            assert record['binding']==binding
        else:
            rows=fun.evaluate(model,scenes,range(16),(0,),True)
            record=dict(binding=binding,joint=sum(v['joint'] for v in rows),
                        quiet=sum(bool(v['quiet_correct']) for v in rows),rows=rows)
            c.dump(path,record)
        panels[key]=dict(joint=record['joint'],quiet=record['quiet'],n=16)
    c.dump(OUT/arm/'done.json',dict(binding=binding,panels=panels))


def main(arm,limit):
    assert limit in (64,N)
    assert arm in ('original','radial','release') and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.70)
    study.overlay.apply_block_checkpointing()
    cfg=c.read(c.CFG)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=cfg.get('deterministic',False)
    stride=cfg['gradient_accumulation_steps']
    assert cfg['batch_size']==stride==B
    folder=OUT/arm
    folder.mkdir(parents=True,exist_ok=True)
    model=fun.net.Net(**cfg['model_params']).cuda()
    bind=dict(script=c.sha(Path(__file__)),design=c.sha(HERE/'cuda-registration.md'),config=c.sha(c.CFG),arm=arm,
              renderer_patch=c.sha(study.training_route.DIFF),inputs=c.sha(HERE.parent/'fresh-inputs.json'),
              native_source=c.sha(Path(study.check.train.__file__)),environment=str(torch.__version__),gpu=torch.cuda.get_device_name())
    if arm=='release':
        model.load_state_dict(c.get_pt(c.TREE/'checkpoints/spatex_variable.pt',c.RELEASE)['model_state_dict'])
        evaluation(model,arm,dict(bind,weights=c.RELEASE))
        return
    module=source(arm)
    ds=study.dataset(module,cfg,'train_data',cfg['random_seed'],study.EPOCH)
    g=torch.Generator().manual_seed(study.check.train._process_seed(study.check.train._epoch_seed(cfg['random_seed'],study.EPOCH),0))
    torch.empty((),dtype=torch.int64).random_(generator=g)
    ids=torch.randperm(len(ds),generator=g)[:N].tolist()
    pop=c.read(study.OUT/'population.json')['rows']
    assert ids[:len(pop)]==[row['uid'] for row in pop] and len(set(ids))==N
    bind.update(sampler=ids,initial=study.PARENT_SHA,renderer=c.sha(Path(module.__file__)),epoch=study.EPOCH)
    opt=fun.net.optimizer(model,**cfg['optim'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**cfg['lr_sched'])
    scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_init_scale'],growth_interval=cfg['amp_growth_interval'])
    checkpoint=folder/'resume.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert state['binding']==bind
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['gpu_rng'])
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        log=state['updates']
        assert state['cursor']==len(log)*B and sum((u['ids'] for u in log),[])==ids[:state['cursor']]
    else:
        state=c.get_pt(study.PARENT,study.PARENT_SHA)
        model.load_state_dict(state['model_state_dict'])
        opt.load_state_dict(state['optim_state_dict'])
        scheduler.load_state_dict(state['lr_sched_state_dict'])
        scaler.load_state_dict(state['scaler_state_dict'])
        study.check.train.set_random_seed(study.check.train._epoch_seed(cfg['random_seed'],study.EPOCH),use_cuda=True,rank=0,deterministic=cfg.get('deterministic',False))
        log=[]
    del state
    names={k:p for k,p in model.named_parameters() if k.startswith(('azim_embedding.','geom_embedding.'))}
    optids={id(p) for g in opt.param_groups for p in g['params']}
    assert any(k.startswith('azim_embedding.') for k in names) and all(p.requires_grad and id(p) in optids for p in names.values())
    def opt_step():
        steps={int(v['step']) for v in opt.state.values()}
        assert len(steps)==1
        return steps.pop()
    assert opt_step()==750+sum(r['updated'] for r in log)
    def publish_progress():
        step=opt_step()
        c.dump(folder/'progress.json',dict(binding=bind,global_step=step,next_sample=len(log)*B,optimizer_updates=step-750,
                                         updates=log,checkpoint=str(checkpoint),checkpoint_bytes=checkpoint.stat().st_size))
    if checkpoint.exists():
        publish_progress()
    for start in range(B*len(log),limit,B):
        tick=time.monotonic()
        batches=[]
        batch_info=[]
        for idx,uid in enumerate(ids[start:start+B],start):
            item,paths,errors,bearings=study.check.visit(module,ds,study.EPOCH,uid)
            info={k:c.tensor_hash(item[k]) for k in ('mixture','target','enrollment','azim_vec','mic_xyz','mic_mask')}
            if idx<len(pop):
                assert all(v==pop[idx][arm][k] for k,v in info.items())
            if arm=='radial':
                assert max(errors)<1e-8
            batch_info.append(dict(uid=uid,hashes=info,paths=paths,target_error_degrees=errors[0]))
            batches.append(study.collate([item]))
        before={k:p.detach().clone() for k,p in names.items()}
        initial=opt_step()
        grads={}
        clip=torch.nn.utils.clip_grad_norm_
        def observe_clip(*args,**kwargs):
            grads.update({k:float(p.grad.detach().float().norm()) for k,p in names.items() if p.grad is not None})
            return clip(*args,**kwargs)
        skips_remaining=cfg['max_nonfinite_gradient_skips_per_epoch']-sum(1-r['updated'] for r in log)
        assert skips_remaining>=0
        with patch.object(torch.nn.utils,'clip_grad_norm_',observe_clip):
            scores=study.check.train.train_epoch_accumulated(model,torch.device('cuda'),opt,batches,None,None,
                    epoch=study.EPOCH,scaler=scaler,accumulation_steps=B,use_amp=True,amp_dtype=torch.float16,
                    grad_clip_norm=cfg['grad_clip_norm'],is_main_process=False,
                    fail_on_nonfinite=cfg.get('fail_on_nonfinite',True),
                    skip_nonfinite_gradients=cfg.get('skip_nonfinite_gradients',False),
                    max_nonfinite_gradient_skips_per_epoch=skips_remaining)
        torch.cuda.synchronize()
        after=opt_step()
        assert after in (initial,initial+1)
        udp={k:float((p.detach()-before[k]).float().norm()) for k,p in names.items()}
        nonfinite=[key for key,norm in grads.items() if not np.isfinite(norm)]
        assert not nonfinite or after==initial
        record=dict(ids=ids[start:start+B],samples=batch_info,global_step=after,updated=after-initial,
                    grad_before_clip={k:(None if k in nonfinite else v) for k,v in grads.items()},
                    nonfinite_gradients=nonfinite,weight_delta=udp,loss=float(scores['loss']),scale=scaler.get_scale(),
                    seconds_including_render=time.monotonic()-tick,peak_vram=torch.cuda.max_memory_allocated(),
                    lr=[g['lr'] for g in opt.param_groups])
        log.append(record)
        c.save_pt(checkpoint,dict(binding=bind,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                  scaler=scaler.state_dict(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),
                  numpy_rng=np.random.get_state(),cursor=start+B,updates=log,completed_evaluations=[]))
        publish_progress()
    if len(log)*B==N:
        evaluation(model,arm,dict(bind,endpoint=c.sha(checkpoint)))

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
