"""A single admitted GPU stage, always run through the two-lock service."""
import fcntl
import math
import os
from pathlib import Path
import resource
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from shared import *
from collections import Counter

START=time.monotonic()


def leases():
    for name,fd in zip(('large-gpu.lock','dicow-second-gpu.lock'),map(int,os.environ['PAIR_LEASE_FDS'].split(',')),strict=True):
        assert os.path.samestat(os.fstat(fd),os.stat(ART/name))
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)


def train(arm,model,start,opt,scale,scenes,manifest,cfg,stage):
    import torch
    from src.training.train import train_epoch_accumulated
    trace,norms=[],[]
    def observe(m,args,kwargs):
        mix,target,enrol,cue=args
        assert m.training and mix.shape==(1,8,16000) and torch.is_autocast_enabled('cuda')
        trace.append(dict(mix=tensor_hash(mix),target=tensor_hash(target),enrollment=tensor_hash(enrol),cue=tensor_hash(cue),
                          xyz=tensor_hash(kwargs['mic_xyz']),mask=tensor_hash(kwargs['mic_mask']),
                          cpu_rng=tensor_hash(torch.get_rng_state()),cuda_rng=tensor_hash(torch.cuda.get_rng_state())))
    model.register_forward_pre_hook(observe,with_kwargs=True)
    clip=torch.nn.utils.clip_grad_norm_
    def checked(*a,**kw):
        norm=clip(*a,**kw)
        norms.append(float(norm))
        return norm
    torch.nn.utils.clip_grad_norm_=checked
    steps=[]
    try:
        for j,plan in enumerate(manifest['schedule'][arm]):
            i=j%4
            labels=targets(arm,j)
            assert plan==dict(step=j+1,scene=i,seed=8000+j,targets=labels)
            b=[route(scenes[i],t) for t in labels]
            torch.manual_seed(plan['seed'])
            torch.cuda.manual_seed_all(plan['seed'])
            t0=time.monotonic()
            r=train_epoch_accumulated(model,torch.device('cuda:0'),opt,b,None,None,scaler=scale,
                    accumulation_steps=2,use_amp=True,amp_dtype=torch.float16,is_main_process=False,
                    grad_clip_norm=cfg['grad_clip_norm'],fail_on_nonfinite=True,
                    skip_nonfinite_gradients=False)
            assert len(trace)==2*(j+1) and {int(s['step']) for s in opt.state.values()}=={2841+j}
            assert len(norms)==j+1 and math.isfinite(norms[-1]) and math.isfinite(r['loss'])
            expected=manifest['sets']['gate']['rows'][i]
            for row,t in zip(trace[-2:],labels,strict=True):
                assert all(row[k]==expected[k] for k in ('mix','enrollment','xyz','mask'))
                assert row['target']==expected['target_paths'][t]['image'] and row['cue']==expected['target_paths'][t]['cue']
            steps.append(dict(**plan,adam_step=2841+j,loss=r['loss'],grad_norm=norms[-1],seconds=time.monotonic()-t0,
                              scaler=scale.state_dict(),delivered=trace[-2:]))
            dump(stage/'updates.json',steps)
    finally:
        torch.nn.utils.clip_grad_norm_=clip
    path=stage/'endpoint.pt'
    save_pt(path,dict(model_state_dict=model.state_dict(),optim_state_dict=opt.state_dict(),scaler_state_dict=scale.state_dict(),
                      arm=arm,updates=STEPS))
    return dict(initial=start,updates=steps,weights_sha256=sha(path),presentations=len(trace),skipped=0)


def evaluate(model,scenes,offset,manifest):
    import torch
    import numpy as np
    from gates import si_snr
    rows=[]
    model.eval()
    with torch.inference_mode():
        for i,s in enumerate(scenes):
            b=s['batch']
            x=b['mixture'].to('cuda:0')
            expected=manifest['rows'][i]
            assert tensor_hash(x)==expected['mix']
            ref=s['images'][:,0].double().numpy()
            mix=x[0,0].double().cpu().numpy()
            baseline=[float(si_snr(mix,t)) for t in ref]
            donor=scenes[(i+offset)%16]['cues']
            cues=[*s['cues'],torch.zeros_like(s['cues'][0]),donor[0],donor[1]]
            predictions={}
            for name,cue in zip(CUES,cues,strict=True):
                with torch.autocast('cuda',dtype=torch.float16):
                    y=model(x,None,b['enrollment'].cuda(),cue[None].cuda(),
                            mic_mask=b['mic_mask'].cuda(),mic_xyz=b['mic_xyz'].cuda())
                audio=y[0,0].float().cpu().double().numpy()
                scores=[float(si_snr(audio,t)) for t in ref]
                predictions[name]=dict(si_snr=scores,si_snri=[v-base for v,base in zip(scores,baseline,strict=True)],
                                       leakage=float(si_snr(audio,ref[1]+ref[2])),cue=tensor_hash(cue),wave=tensor_hash(y))
            rows.append(dict(scene=i,mix=expected['mix'],baseline=baseline,cues=predictions,donor=(i+offset)%16))
    return rows


def main():
    import torch
    import overlay
    from src.training import network_TACDeFTAN2 as net
    job,stage_id=sys.argv[1:]
    stage=HERE/job/stage_id
    leases()
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-') and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(float(os.environ['PAIR_MEMORY_FRACTION']),0)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.manual_seed(230)
    overlay.apply_block_checkpointing()
    cfg=read(CFG)
    manifest=read(HERE/'preflight.json')
    assert sha(CFG)==manifest['config_sha'] and sha(HERE/'PREREG.md')==manifest['registration']
    model=net.Net(**cfg['model_params']).cuda()
    kind,arm,*split=stage_id.split('-')
    if kind=='train' or arm=='initial':
        path,expected=INPUT/'hold3.pt',HOLD
    elif arm=='85':
        path,expected=TREE/'checkpoints/spatex_variable.pt',RELEASE
    else:
        path=stage.parent/f'train-{arm}'/'endpoint.pt'
        expected=read(path.parent/'done.json')['weights_sha256']
    payload=get_pt(path,expected)
    model.load_state_dict(payload['model_state_dict'],strict=True)
    key=split[0] if split else 'gate'
    group=manifest['sets'][key]
    scenes=[get_pt(filepath(key,r['i']),r['sha256']) for r in group['rows'][:4 if kind=='train' else 16]]
    if kind=='train':
        opt=net.optimizer(model,**cfg['optim'])
        opt.load_state_dict(payload['optim_state_dict'])
        scale=torch.amp.GradScaler('cuda',enabled=True)
        scale.load_state_dict(payload['scaler_state_dict'])
        initial=dict(model=state_hash(model.state_dict()),adam=state_hash(opt.state_dict()),scaler=state_hash(scale.state_dict()))
        assert initial==manifest['common_initial']
        assert {int(s['step']) for s in opt.state.values()}=={2840}
        result=train(arm,model,initial,opt,scale,scenes,manifest,cfg,stage)
    else:
        assert kind=='eval'
        result=dict(rows=evaluate(model,scenes,group['shuffle_offset'],group),weights_sha256=expected)
    torch.cuda.synchronize()
    result.update(stage=stage_id,elapsed_seconds=time.monotonic()-START,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(0),uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    dump(stage/'done.json',result)


if __name__=='__main__':
    main()
