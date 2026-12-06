"""Increase utterance diversity alone in the existing sixteen fixed scenes."""
from pathlib import Path
import json
import random
import sys
import time
from unittest.mock import patch

entry=time.time()
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from lease import lease_end,room_for_checkpoint
arm=sys.argv[1]
operation=sys.argv[2]
until=int(sys.argv[3])
old=D.parent/'completion-20261203/spatex/single'
if arm=='corrected':
    sys.path.insert(0,str(D.parent/'spatex-full-pair-training/direction/corrected'))
    import local
    local.modules()
sys.path.insert(0,str(old))
import functional as f
from functional import s,np,torch
from gates import collate
DUE=lease_end()
bearing=operation in ('swapped-placement','fixed-placement')
out=D/('bearing-swap' if bearing else 'diverse')/arm
out.mkdir(exist_ok=True,parents=True)
parent=D/'spx-endpoints'/arm/'levels/128.pt'
fixed=f.OUT.parent/'matched-supervision'/arm/'levels/checkpoint.pt'
if bearing:parent=fixed
ck=out/'resume.pt'
cfg=s.read(s.CFG)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.cuda.set_per_process_memory_fraction(.7)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(True,warn_only=True)
f.overlay.apply_block_checkpointing()
m=f.net.Net(**cfg['model_params']).cuda()
opt=f.net.optimizer(m,**cfg['optim'])
scaler=torch.amp.GradScaler('cuda')
sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**cfg['lr_sched'])
source=(fixed if operation in ('fixed-dev','fixed-placement') else ck if ck.exists() else parent)
c=torch.load(source,map_location='cpu',weights_only=False,mmap=True)
origin=3352 if bearing else 3224
i=c.get('diversity_updates',0)
gs=c['global_step']
m.load_state_dict(c['model']);opt.load_state_dict(c['optimizer'])
sched.load_state_dict(c['scheduler']);scaler.load_state_dict(c['scaler'])
torch.set_rng_state(c['cpu_rng']);torch.cuda.set_rng_state(c['gpu_rng'])
random.setstate(c['python_rng']);np.random.set_state(c['numpy_rng'])
history=c.get('diversity_curve',[])
del c
meta=s.read(s.HERE/'preflight.json')
if bearing and not (D/'spx-dev-placement.json').exists():
    from spx_validation_placement import record
    record(f,cfg['val_data'],meta,D/'spx-dev-placement.json')
def emit(kind,start,**info):
    with (out/'timing.jsonl').open('a') as log:
        print(json.dumps(dict(kind=kind,start=start,end=time.time(),operation=operation,**info)),file=log)
@torch.inference_mode()
def placement_development(val,levels=(-9,0,9)):
    m.eval()
    rows=[]
    for idx,fixture in enumerate(val):
        for level in levels:
            scores=[];losses=[]
            for target in (0,1):
                item,images=f.batch(fixture,target,level,False,False)
                item['enrollment']=fixture['enrollments'][0]
                mix,gt,en,cue,mask,xyz,_=f.ds.unpack_batch(item,'cuda')
                opts={'enrolled_activity_target':images[:1].cuda()} if arm=='corrected' else {}
                with torch.autocast('cuda',dtype=torch.float16):
                    pred,loss=m(mix,gt,en,cue,mic_mask=mask,mic_xyz=xyz,**opts)
                wave=pred[0,0].float().cpu().double().numpy()
                scores.append([float(f.si_snr(wave,im[0].double().numpy())) for im in images])
                losses.append(float(loss))
            chosen=np.argmax(scores,axis=1).tolist()
            quiet=int(images[:,0].double().square().mean(1).argmin()) if level else None
            rows.append(dict(scene=idx,level=level,chosen=chosen,si_snr=scores,loss=losses,
                             joint=chosen==[0,1],quiet_target=quiet,quiet_correct=chosen[quiet]==quiet if quiet is not None else None))
    return rows
def eval_dev():
    tick=time.time()
    val=f.scene_table('validation',meta)
    rows=placement_development(val) if bearing else f.evaluate(m,val,range(16),(-9,0,9),False)
    for r in rows:
        b,im=f.batch(val[r['scene']],0,r['level'],False,False)
        mix=b['mixture'][0,0].double().numpy()
        r['requested_si_snri']=[r['si_snr'][t][t]-float(f.si_snr(mix,im[t,0].double().numpy())) for t in (0,1)]
    s.dump(out/(operation+'-dev.json'),dict(global_step=gs,additional_updates=until,source=str(source),rows=rows))
    emit('development',tick,global_step=gs)
if operation=='fixed-dev':
    assert gs==origin+until
    emit('initialization',entry)
    eval_dev()
    sys.exit(0)
assert gs==origin+(until if operation=='fixed-placement' else i)
gate=f.scene_table('gate',meta)
dataset=f.ds.LibriSpeechTSEDataset(**cfg['train_data'],random_seed=230,return_source_components=True)
dataset.set_epoch(0)
load=f.ds._load_wav
banks=[]
for row in ([] if bearing else meta['sets']['gate']['rows']):
    srcs=[Path(v) for v in row['source_utterances'][:2]]
    enroll=Path(row['enrollment_utterance'])
    second_enrollment=next(x for x in sorted(srcs[1].parent.parent.rglob('*.flac')) if x!=srcs[1])
    banks.append({str(v):[x for x in sorted(v.parent.parent.rglob('*.flac')) if x not in (v,enroll,second_enrollment)] for v in srcs})
native_room=f.ds._generate_room_rirs
room_cache={}
def scene(idx,iteration):
    mapping=banks[idx]
    used=[]
    def substitute(path,sr,length,rng=None):
        existing=load(path,sr,length,rng)
        if str(path) not in mapping:return existing
        candidates=mapping[str(path)]
        stream=random.Random((iteration+1)*19391+idx*37+len(used))
        new=candidates[stream.randrange(len(candidates))]
        used.append(str(new))
        return load(str(new),sr,length,stream)
    def fixed_room(angles,**kw):
        rng=kw['rng']
        before=rng.getstate()
        coordinates=kw['mic_xyz'].detach().cpu().numpy()
        signature=(tuple(angles),kw['n_mics'],kw['mic_spacing'],kw['sr'],tuple(kw['room_dim']),
                   kw['rt60'],kw['source_distance'],kw['mic_height'],kw['return_direct'],coordinates.tobytes(),before)
        if idx not in room_cache:
            room_dims=np.asarray(kw['room_dim'][:2],dtype=float)
            centre=.5*room_dims
            ref=np.radians(np.asarray(angles,dtype=float))
            intended=kw['source_distance']*np.stack((np.sin(ref),np.cos(ref)),axis=1)
            placed=np.clip(centre+intended,.05,room_dims-.05)-centre
            realized=np.degrees(np.arctan2(placed[:,0],placed[:,1]))
            angle_errors=np.abs((realized-np.asarray(angles)+180)%360-180)
            if not (out/f'room-{idx:02}.json').exists():
                s.dump(out/f'room-{idx:02}.json',dict(scene=idx,room_dim=kw['room_dim'],source_distance=kw['source_distance'],
                    requested=list(angles),realized_degrees=realized.tolist(),absolute_error=angle_errors.tolist(),
                    renderer_file=str(Path(f.ds.__file__).resolve())))
            responses=native_room(angles,**kw)
            room_cache[idx]=(signature,rng.getstate(),responses)
        saved,after,responses=room_cache[idx]
        assert saved==signature
        rng.setstate(after)
        return responses
    with patch.object(f.ds,'_load_wav',substitute),patch.object(f.ds,'_generate_room_rirs',fixed_room):
        item=dataset[meta['sets']['gate']['rows'][idx]['i']]
    b=collate([item])
    cue=torch.stack([dataset._get_azim_vector(a) for a in item['metadata']['source_azimuths_deg']])
    assert len(used)==2 and torch.equal(cue,gate[idx]['cues']) and torch.equal(b['mic_xyz'],gate[idx]['batch']['mic_xyz'])
    assert torch.equal(b['enrollment'],gate[idx]['enrollments'][0])
    return dict(batch=b,images=item['source_components'],cues=cue,enrollments=gate[idx]['enrollments']),used
# Keep speech, room, level and requested target identity fixed while exchanging bearings.
# The azimuth sampler consumes its original RNG draw before the deterministic exchange.
swapped={}
def placement(idx,iteration):
    if (iteration//4)%2==0:
        return gate[idx],['original']
    if idx not in swapped:
        sample_angles=dataset._sample_azimuths
        def exchange(*args):
            angles=sample_angles(*args)
            return [angles[1],angles[0],*angles[2:]]
        with patch.object(dataset,'_sample_azimuths',exchange):
            item=dataset[meta['sets']['gate']['rows'][idx]['i']]
        b=collate([item])
        cue=torch.stack([dataset._get_azim_vector(a) for a in item['metadata']['source_azimuths_deg']])
        original=gate[idx]
        assert torch.equal(cue[:2],original['cues'][[1,0]])
        assert torch.equal(b['enrollment'],original['enrollments'][0])
        assert torch.equal(b['mic_xyz'],original['batch']['mic_xyz'])
        images=item['source_components']
        scale=(original['images'][0,0].double().square().mean()/images[0,0].double().square().mean()).sqrt()
        swapped[idx]=dict(batch=b,images=images*scale.to(images.dtype),cues=cue,enrollments=original['enrollments'])
    return swapped[idx],['swapped']
def eval_placements():
    tick=time.time()
    rows={}
    for name,fixtures in [('original',gate),('exchanged',[placement(idx,4)[0] for idx in range(len(gate))])]:
        rows[name]=placement_development(fixtures,levels=(0,))
    s.dump(out/(operation+'-train-placements.json'),dict(global_step=gs,rows=rows))
    emit('train_placement_evaluation',tick,global_step=gs)
if operation=='fixed-placement':
    emit('initialization',entry)
    if not (out/(operation+'-train-placements.json')).exists():eval_placements()
    eval_dev()
    sys.exit(0)
emit('initialization',entry)
while i<until:
    if DUE-time.monotonic()<16:sys.exit(74)
    if not room_for_checkpoint(out,56_100_000):sys.exit(75)
    tick=time.time()
    j0=(256 if bearing else 128)+i
    batch=[];speech=[]
    for pair in range(4):
        idx=(4*j0+pair)%16
        fixture,ids=placement(idx,i) if bearing else scene(idx,i)
        speech.append(dict(scene=idx,new_speech=ids))
        for j in (2*pair,2*pair+1):
            target=(j0+j)%2
            level=(-9,0,9)[(j0+pair)%3]
            item,images=f.batch(fixture,target,level,False,False)
            if arm!='single':item['enrollment']=fixture['enrollments'][0]
            if arm=='corrected':item['enrolled_activity_target']=images[:1]
            batch.append(item)
    loaded=time.time()
    torch.manual_seed(81000+gs);torch.cuda.manual_seed_all(81000+gs)
    report=f.train.train_epoch_accumulated(m,torch.device('cuda'),opt,batch,None,None,scaler=scaler,
        accumulation_steps=8,use_amp=True,amp_dtype=torch.float16,is_main_process=False,grad_clip_norm=cfg['grad_clip_norm'],
        fail_on_nonfinite=True,skip_nonfinite_gradients=False)
    torch.cuda.synchronize()
    i+=1;gs+=1
    assert {int(v['step']) for v in opt.state.values()}=={gs}
    end=time.time()
    history.append(dict(step=i,adam=gs,loss=report['loss'],renderer_seconds=loaded-tick,train_seconds=end-loaded,speech=speech))
    s.save_pt(ck,dict(global_step=gs,diversity_updates=i,diversity_curve=history,model=m.state_dict(),optimizer=opt.state_dict(),
        scheduler=sched.state_dict(),scaler=scaler.state_dict(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),
        python_rng=random.getstate(),numpy_rng=np.random.get_state(),parent=str(parent),arm=arm))
    s.dump(out/'progress.json',dict(updates=i,adam=gs,checkpoint=str(ck),train_seconds=sum(v['train_seconds'] for v in history),
        renderer_seconds=sum(v['renderer_seconds'] for v in history),distinct_rooms_in_process=len(room_cache),loss=history[-1]['loss']))
    emit('checkpoint',end,step=i)
if until==(32 if bearing else 128):
    if bearing and not (out/(operation+'-train-placements.json')).exists():eval_placements()
    if not (out/(operation+'-dev.json')).exists():eval_dev()
