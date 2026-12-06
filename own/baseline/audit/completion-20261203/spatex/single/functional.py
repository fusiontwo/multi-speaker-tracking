"""Controlled, resumable single-target fixed-four training with speaker-consistent enrollment."""
import argparse
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch
import hashlib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/'audit/spatex-full-pair-training'))
import shared as s
import overlay
from gates import si_snr
from src.training import train
from src.training import dataset as ds
from src.training import network_TACDeFTAN2 as net

OUT = s.ART/'outputs/spatex-fixed4-single-radial-20261203/functional'
STAGES = ('one','four','levels','natural')


def scene_table(split, manifest):
    scenes = []
    for row in manifest['sets'][split]['rows']:
        value = s.get_pt(s.filepath(split,row['i']), row['sha256'])
        assert value['images'].shape==(3,8,16000)
        assert torch.equal(value['batch']['target'][0],value['images'][0])
        path = Path(row['source_utterances'][1])
        speaker = path.parent.parent
        assert speaker.name == row['speakers'][1] and row['speakers'][0]!=speaker.name
        other = next(f for f in sorted(speaker.rglob('*.flac')) if f!=path)
        wav = ds._load_wav(str(other),8000,24000,random.Random(600+row['i']))
        enroll = torch.as_tensor(wav).reshape_as(value['batch']['enrollment'])
        value['enrollments'] = (value['batch']['enrollment'], enroll)
        scenes.append(value)
    return scenes


def batch(scene, target, level, natural, zero):
    images = scene['images'][:3 if natural else 2].clone()
    if not natural:
        source_energy = images[:,0].double().square().mean(1)
        images[1] *= float(torch.sqrt(source_energy[0]/source_energy[1])) * 10**(level/20)
    mix = sum(images[1:],images[0])
    data = dict(scene['batch'], mixture=mix[None], target=images[target:target+1],
                enrollment=scene['enrollments'][target], azim_vec=scene['cues'][target:target+1])
    if zero:
        data['azim_vec']=torch.zeros_like(data['azim_vec'])
    return data,images


@torch.inference_mode()
def evaluate(model, scenes, ids, levels, natural=False):
    model.eval()
    rows=[]
    for idx in ids:
        for level in levels:
            source=scenes[idx]
            b,images=batch(source,0,level,natural,False)
            mix,_,en,_,mask,xyz,_=ds.unpack_batch(b,'cuda')
            ref=images[:,0].double().numpy()
            result=[]
            zero=torch.zeros_like(source['cues'][0])
            donor=scenes[(idx+1)%len(scenes)]['cues'][0]
            hashes=[]
            for cue in (*source['cues'][:2],zero,donor):
                with torch.autocast('cuda',dtype=torch.float16):
                    out=model(mix,None,en,cue[None].cuda(),mic_mask=mask,mic_xyz=xyz)
                wave=out[0,0].float().cpu().double().numpy()
                hashes.append(hashlib.sha256(wave.tobytes()).hexdigest())
                result.append([float(si_snr(wave,v)) for v in ref])
            if idx==0 and level==0:
                with torch.autocast('cuda',dtype=torch.float16):
                    duplicate=model(mix,None,en,zero[None].cuda(),mic_mask=mask,mic_xyz=xyz)
                stable=hashlib.sha256(duplicate[0,0].float().cpu().double().numpy().tobytes()).hexdigest()
                assert stable==hashes[2]
            score=np.array(result)
            assert np.isfinite(score).all()
            chosen=score.argmax(1).tolist()
            quiet=None if (not natural and level==0) else int(images[:2,0].double().square().mean(1).argmin())
            rows.append(dict(scene=idx,level=level,si_snr=result,chosen=chosen,
                             wave_sha256=hashes,joint=chosen[:2]==[0,1],quiet_target=quiet,
                             quiet_correct=chosen[quiet]==quiet if quiet is not None else None))
    return rows


def checkpoint(model,opt,scaler,scheduler,n,updates,completed,binding):
    return dict(binding=binding, global_step=2840+n, next_sample=n*8, model=model.state_dict(),optimizer=opt.state_dict(),
                scaler=scaler.state_dict(), scheduler=scheduler.state_dict(),py_rng=random.getstate(),
                numpy_rng=np.random.get_state(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),
                updates=updates, evaluations=completed)


def run(arm):
    cfg=s.read(s.CFG)
    meta=s.read(s.HERE/'preflight.json')
    assert cfg['model_params']['cue_mode']=='doa_only' and s.sha(s.CFG)==meta['config_sha']
    assert cfg['batch_size']==cfg['gradient_accumulation_steps']==8
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.70)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    overlay.apply_block_checkpointing()
    source=scene_table('gate',meta)
    val=scene_table('validation',meta)
    fresh_record=s.read(HERE/'fresh-inputs.json')
    assert fresh_record['thresholds']==dict(joint=12,quiet=12,n=16)
    fresh=[]
    for row in fresh_record['rows']:
        scene=s.get_pt(Path(row['path']),row['sha256'])
        assert s.tensor_hash(scene['batch']['mixture'])==row['mix']
        scene['enrollments']=(scene['batch']['enrollment'],None)
        fresh.append(scene)
    dest=OUT/arm
    dest.mkdir(parents=True,exist_ok=True)
    bind=dict(arm=arm,script=s.sha(Path(__file__)),design=s.sha(HERE/'functional-registration.md'),
              inputs=s.sha(s.HERE/'preflight.json'),hold=s.HOLD,release=s.RELEASE,config=s.sha(s.CFG),
              fresh=s.sha(HERE/'fresh-inputs.json'),device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    model=net.Net(**cfg['model_params']).cuda()
    if arm=='release':
        model.load_state_dict(s.get_pt(s.TREE/'checkpoints/spatex_variable.pt',s.RELEASE)['model_state_dict'])
        for key,sc,levels,natural in [('levels',source,(-9,0,9),False),('fresh',fresh,(0,),True)]:
            path=dest/(key+'.json')
            if not path.exists():
                s.dump(path,dict(binding=bind,rows=evaluate(model,sc,range(16),levels,natural)))
            else:
                assert s.read(path)['binding']==bind
        panel=s.read(dest/'fresh.json')['rows']
        first=next(r for r in s.read(dest/'levels.json')['rows'] if r['scene']==0 and r['level']==0)
        s.dump(dest/'done.json',dict(binding=bind,one=first['joint'],fresh_joint=sum(r['joint'] for r in panel),
                                    fresh_quiet=sum(r['quiet_correct'] for r in panel)))
        return
    opt=net.optimizer(model,**cfg['optim'])
    scaler=torch.amp.GradScaler('cuda')
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**cfg['lr_sched'])
    statefile=dest/'checkpoint.pt'
    if statefile.exists():
        old=torch.load(statefile,weights_only=False,map_location='cpu')
        assert old['binding']==bind
        model.load_state_dict(old['model'])
        opt.load_state_dict(old['optimizer'])
        scaler.load_state_dict(old['scaler'])
        scheduler.load_state_dict(old['scheduler'])
        torch.set_rng_state(old['cpu_rng'])
        torch.cuda.set_rng_state(old['gpu_rng'])
        random.setstate(old['py_rng'])
        np.random.set_state(old['numpy_rng'])
        records,completed=old['updates'],old['evaluations']
        assert old['next_sample']==len(records)*8 and old['global_step']==2840+len(records)
    else:
        old=s.get_pt(s.INPUT/'hold3.pt',s.HOLD)
        model.load_state_dict(old['model_state_dict'])
        opt.load_state_dict(old['optim_state_dict'])
        scaler.load_state_dict(old['scaler_state_dict'])
        if 'lr_sched_state_dict' in old:
            scheduler.load_state_dict(old['lr_sched_state_dict'])
        records,completed=[],{}
    del old
    groups={k:p for k,p in model.named_parameters() if k.startswith(('azim_embedding.','geom_embedding.'))}
    optids={id(v) for g in opt.param_groups for v in g['params']}
    assert any(k.startswith('azim_embedding.') for k in groups) and all(p.requires_grad and id(p) in optids for p in groups.values())
    maxstages=1 if arm=='zero' else len(STAGES)
    control=s.read(OUT/'release/done.json')
    assert control['binding']['script']==bind['script']
    for nstage,name in enumerate(STAGES[:maxstages]):
        ids=list(range((1,4,16,16)[nstage]))
        natural=name=='natural'
        def validate():
            return evaluate(model,source,ids,(0,) if natural else (-9,0,9),natural)
        if name+'-before' not in completed:
            completed[name+'-before']=validate()
        for i in range(max(len(records),64*nstage),64*(nstage+1)):
            # Each target has exactly the same level exposure within every eight presentations.
            batches=[]
            indices=[]
            for j in range(8):
                slot=(i*4+j//2)%len(ids)
                target=(i+j)%2
                level=(0,-9,9)[(i+j//2)%3] if name=='levels' else 0
                b,_=batch(source[slot],target,level,natural,arm=='zero')
                batches.append(b)
                indices.append((slot,target,level))
            seed=80000+i
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            before={k:p.detach().float().clone() for k,p in groups.items()}
            grad={}
            clip=torch.nn.utils.clip_grad_norm_
            def inspect_clip(*args,**kwargs):
                for key,param in groups.items():
                    if param.grad is not None:
                        grad[key]=float(param.grad.detach().float().norm())
                return clip(*args,**kwargs)
            t=time.monotonic()
            with patch.object(torch.nn.utils,'clip_grad_norm_',inspect_clip):
                score=train.train_epoch_accumulated(model,torch.device('cuda'),opt,batches,None,None,
                    scaler=scaler,accumulation_steps=8,use_amp=True,amp_dtype=torch.float16,
                    grad_clip_norm=cfg['grad_clip_norm'],is_main_process=False,fail_on_nonfinite=True,skip_nonfinite_gradients=False)
            torch.cuda.synchronize()
            assert {int(v['step']) for v in opt.state.values()}=={2841+i}
            updates={k:float((p.detach().float()-before[k]).norm()) for k,p in groups.items()}
            assert grad and np.isfinite(list(grad.values())).all() and np.isfinite(score['loss'])
            records.append(dict(step=2841+i,stage=name,items=indices,loss=score['loss'],grad=grad,change=updates,
                                lr=opt.param_groups[0]['lr'],scale=scaler.get_scale(),seconds=time.monotonic()-t,
                                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
            s.save_pt(statefile,checkpoint(model,opt,scaler,scheduler,i+1,records,completed,bind))
            s.dump(dest/'progress.json',dict(binding=bind,updates=len(records),next_sample=8*len(records),
                                            checkpoint=str(statefile),last=records[-1]))
        if name not in completed:
            completed[name]=validate()
            s.dump(dest/(name+'.json'),dict(binding=bind,baseline=completed[name+'-before'],endpoint=completed[name]))
        joint=[v['joint'] for v in completed[name] if v['level']==0]
        if sum(joint)*4 < 3*len(joint) or not control['one'] or name=='natural':
            if name=='natural':
                completed['independent']=evaluate(model,val,list(range(16)),(0,),True)
                completed['fresh']=evaluate(model,fresh,list(range(16)),(0,),True)
                completed['functional_controls_and_gate']=bool(control['fresh_joint']>=12 and control['fresh_quiet']>=12 and
                    all(sum(row[k] for row in completed[g])>=12 for k in ('joint','quiet_correct') for g in ('natural','fresh')))
            s.save_pt(statefile,checkpoint(model,opt,scaler,scheduler,len(records),records,completed,bind))
            s.dump(dest/'done.json',dict(binding=bind,ended=name,completed=completed,steps=len(records),
                                        checkpoint_sha256=s.sha(statefile)))
            return
    s.dump(dest/'done.json',dict(binding=bind,completed=completed,steps=len(records),checkpoint_sha256=s.sha(statefile)))


def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    meta=s.read(s.HERE/'preflight.json')
    splits={}
    for split in ('gate','validation'):
        scenes=scene_table(split,meta)
        records=[]
        for idx,scene in enumerate(scenes):
            a,im=batch(scene,0,0,False,False)
            b,_=batch(scene,1,0,False,False)
            assert torch.equal(a['mixture'],b['mixture'])
            assert torch.equal(a['target'][0],im[0]) and torch.equal(b['target'][0],im[1])
            assert not torch.equal(a['enrollment'],b['enrollment']) and not torch.equal(a['azim_vec'],b['azim_vec'])
            assert torch.equal(a['mic_xyz'],b['mic_xyz']) and torch.equal(a['mic_mask'],b['mic_mask'])
            assert abs(float(10*torch.log10(im[0,0].double().square().mean()/im[1,0].double().square().mean())))<1e-5
            z0,_=batch(scene,0,0,False,True)
            z1,_=batch(scene,1,0,False,True)
            assert torch.equal(z0['azim_vec'],z1['azim_vec']) and not torch.any(z0['azim_vec'])
            records.append(dict(scene=idx,mix=s.tensor_hash(a['mixture']),enroll=[s.tensor_hash(v) for v in scene['enrollments']]))
        splits[split]=records
    s.dump(HERE/'functional-inputs.json',dict(registration=s.sha(HERE/'functional-registration.md'),splits=splits))
    print('32 authenticated two-source scenes; two requested speakers and zero controls per scene')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=['direction','zero','release','check'])
    arm=parser.parse_args().arm
    check() if arm=='check' else run(arm)
