"""Continue the trained four-orientation model on continuous and then arbitrary array geometry."""
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import signal
import time
import jax
import jax.numpy as jnp
import numpy as np

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('followup_phase_curriculum',here/'phase_curriculum.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
native,R=base.native,base.R
out=here/'phase-transfer'
parent=here/'phase-curriculum'
read=base.read

def run():
    signal.signal(signal.SIGTERM,base.request_stop)
    signal.signal(signal.SIGUSR1,base.request_stop)
    out.mkdir(exist_ok=True)
    if (out/'complete.json').is_file():return
    previous=read(parent/'complete.json')
    if previous['stop']!='schedule complete':
        R.write_json(out/'complete.json',dict(status='parent stopped on constant known output',updates=0,official_updates=0))
        return
    source=read(parent/'cursor.json')
    assert source['k']==4 and source['stage_step']==48000
    scope,template=native.setup()
    jax.config.update('jax_compilation_cache_dir',str(R.OUT/'jax-cache'))
    schedule=[('continuous_yaw',12000),('arbitrary_array',24000)]
    init=Path(previous['endpoint'])
    binding=dict(parent_model_and_adam=native.sha(init),parent_step=source['adam_step'],code=native.sha(Path(__file__)),
                 source_code=native.sha(Path(base.__file__)),schedule=[list(x) for x in schedule],batch=128,
                 seed='Both source and microphone streams continue from the four-yaw endpoint',
                 source_geometry='clean free-field; four microphones; global labels; native three-head loss',
                 official_updates=0)
    cp=out/'cursor.json'
    cur=read(cp) if cp.exists() else None
    if cur:
        assert cur['binding']==binding and native.sha(out/cur['file'])==cur['sha256']
    state=R.tree_load(out/cur['file'] if cur else init,template)
    src=np.random.default_rng();geo=np.random.default_rng()
    streams=cur['streams'] if cur else source['inputs']
    src.bit_generator.state=streams['source'];geo.bit_generator.state=streams['geometry']
    pool=R.load_pool(R.train_pool_files(9,900))
    panels,order=base.panel(scope,4,pool[600:])
    same_world=np.random.default_rng(999)
    native.gate._gate3d_microphones(same_world,512,4)
    mics=native.gate._gate3d_microphones(None,512,4,geometry_rng=np.random.default_rng(17),continuous=True)
    dry,d,xyz,labels,az=native.gate._gate3d_source_scene(deepcopy(same_world),mics,pool[600:],R.grids())
    panels['novel_yaw']=(np.asarray(scope['render'](dry,d)),xyz,labels[:,0],az)
    @jax.jit
    def logits(params,wav,coords):
        model=scope['nnx'].merge(scope['gd'],params,scope['rest'])
        return R.forward_logits(model,scope['ut'].get_mag_phase_features(wav,hparams=scope['hp']),coords)[0]
    if not (out/'four-yaw-transfer.json').exists():
        R.write_json(out/'four-yaw-transfer.json',base.metrics(logits,state[0],panels['novel_yaw'],order,True))
    history=cur['history'] if cur else []
    total=cur['updates'] if cur else 0
    active=cur['active_seconds'] if cur else 0.
    slot=cur['slot'] if cur else 1
    start=time.monotonic()
    admission_end=float(os.environ.get('BASELINE_STAGE_ADMISSION_END','inf'))
    save_by=float(os.environ.get('BASELINE_STAGE_SAVE_BY','inf'))
    for ix,(name,limit) in enumerate(schedule):
        if cur and ix<cur['stage']:continue
        if time.time()>=admission_end:return
        step=cur['stage_step'] if cur and ix==cur['stage'] else 0
        losses=cur['pending_loss'] if cur and ix==cur['stage'] else []
        while step<limit:
            if ix==0:mics=native.gate._gate3d_microphones(None,128,4,geometry_rng=geo,continuous=True)
            else:mics=native.gate._gate3d_microphones(geo,128,4)
            batch=native.gate._gate3d_source_scene(src,mics,pool[:600],R.grids())[:4]
            params,adam,l=scope['step'](*state,*map(jnp.asarray,batch));loss=float(l)
            assert np.isfinite(loss)
            step+=1;total+=1;losses.append(loss)
            if step%1000==0:
                old_m=next(s.mu for s in state[1] if hasattr(s,'mu'))
                new_m=next(s.mu for s in adam if hasattr(s,'mu'))
                def az_kernel(m):
                    return np.asarray(jax.tree.leaves(m['dense_azimuth']['kernel'])[0],dtype='f8')
                b1=R.CFG['adamw']['b1']
                grad=(az_kernel(new_m)-b1*az_kernel(old_m))/(1-b1)
                row=dict(stage=name,stage_step=step,updates=total,loss=float(np.mean(losses)),
                         azimuth_class_gradient_l2=np.linalg.norm(grad,axis=0).tolist())
                losses=[]
                train_logits=np.asarray(logits(params,scope['render'](*batch[:2]),batch[2]))
                train_labels=batch[3][:,0]
                row.update(train_class_hist=np.bincount(train_logits.argmax(1),minlength=train_logits.shape[1]).tolist(),
                           train_correct_logit=float(train_logits[np.arange(128),train_labels].mean()),
                           train_class23_logit=float(train_logits[:,23].mean()))
                if step==limit:
                    row['evaluation']={key:base.metrics(logits,params,p,order,True) for key,p in panels.items()}
                history.append(row)
            state=params,adam
            finishing=base.stop or time.time()>=save_by
            save_at_admission=(time.time()>=admission_end and not (out/'sealed-at-admission.json').exists())
            if step%500==0 or step==1 or finishing or save_at_admission:
                slot=1-slot;weights=out/f'rolling-{slot}.npz';R.tree_save(weights,state)
                adam_step=next(int(s.count) for s in adam if hasattr(s,'mu'))
                assert adam_step==source['adam_step']+total
                cur=dict(binding=binding,stage=ix,stage_name=name,stage_step=step,updates=total,adam_step=adam_step,
                         sample_exposure=128*total,active_seconds=active+time.monotonic()-start,
                         streams=dict(source=src.bit_generator.state,geometry=geo.bit_generator.state),
                         slot=slot,file=weights.name,sha256=native.sha(weights),history=history,pending_loss=losses)
                R.write_json(cp,cur)
                if save_at_admission:R.write_json(out/'sealed-at-admission.json',dict(stage=name,step=step,adam_step=adam_step))
            if finishing:return
        endpoint=out/(name+'-endpoint.npz')
        if not endpoint.exists():os.link(out/cur['file'],endpoint)
    R.write_json(out/'complete.json',dict(status='completed',updates=total,endpoint=str(endpoint),history=history,official_updates=0))

if __name__=='__main__':run()
