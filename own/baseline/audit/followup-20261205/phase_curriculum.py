"""Recover the first observed +50-degree optimizer state on nested known microphone arrays."""
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import sys
import time
import jax
import jax.numpy as jnp
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
replay=here.parent/'completion-20261203/phasecoder/replay'
sys.path.insert(0,str(here.parent/'phasecoder-geometry-followup/exposure'))
import train as native
sys.path.insert(0,str(replay/'components'))
from loss import load_leaves

out=here/'phase-curriculum'
read=lambda p:json.loads(p.read_bytes())
R=native.R
stop=False

def request_stop(signum, frame):
    global stop
    stop=True

def panel(scope,k,pool):
    rng=np.random.default_rng(999)
    novel=native.gate._gate3d_microphones(rng,512,4)
    known=native.gate._gate3d_microphones(None,512,4,native.bank_for(k),np.random.default_rng(17))
    order_rng=np.random.default_rng(5)
    order=(np.arange(4)[None,:]-order_rng.integers(1,4,len(known))[:,None])%4
    panels={}
    for name,mics in [('known',known),('unseen',novel)]:
        dry,d,coords,labels,truth=native.gate._gate3d_source_scene(deepcopy(rng),mics,pool,R.grids())
        panels[name]=(np.asarray(scope['render'](dry,d)),coords,labels[:,0],truth)
    return panels,order

def metrics(logit_fn,params,p,order,geometry_control):
    waves,coords,labels,truth=p
    def scores(g):
        return np.concatenate([np.asarray(logit_fn(params,waves[i:i+128],g[i:i+128])) for i in range(0,len(labels),128)])
    logits=scores(coords)
    forced=logits[:,:R.NO_AZ].argmax(1);full=logits.argmax(1)
    row=native.gate._gate3d_azimuth_metrics(np.stack((forced,full),axis=1),truth,R.grids()[0])
    row.update(class_counts=np.bincount(full,minlength=logits.shape[1]).tolist(),
               class23_share=float(np.mean(full==23)),correct_logit=float(np.mean(logits[np.arange(len(labels)),labels])))
    if geometry_control or np.unique(full).size==1:
        crossed=scores(coords[np.arange(len(coords))[:,None],order])
        row['geometry_changed_argmax']=int(np.count_nonzero(full!=crossed.argmax(1)))
        row['geometry_logit_mean_absolute_change']=float(np.mean(np.abs(logits-crossed)))
    return row

def run():
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGUSR1,request_stop)
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    record=replay/'complete.json'
    if not record.exists():record=replay/'cursor.json'
    collapse=read(record)
    if 'first_plus50' not in collapse['events']:raise ValueError('Missing committed +50-degree transition')
    event=replay/collapse['events']['first_plus50']
    witness=read(event/'event.json')
    if 'event_manifests' in collapse:
        assert native.sha(event/'event.json')==collapse['event_manifests'][collapse['events']['first_plus50']]
    assert witness['direction_class']==23 and witness['exact_native_model_and_adam_replay']
    scope,template=native.setup()
    scope['jax'].config.update('jax_compilation_cache_dir',str(R.OUT/'jax-cache'))
    pool=R.load_pool(R.train_pool_files(9,900))
    ordered=((1,12000),(2,24000),(4,48000))
    definition=dict(diagnostic=True,parent=str(event),parent_step=witness['step'],parent_event=native.sha(event/'event.json'),
                    schedule=ordered,architecture=R.SMALL,weights=[1.,1.,.5],batch=128,layout=R.MIC_LAYOUT,
                    optimizer='carried native AdamW; fresh deterministic source and geometry streams at first diagnostic update',
                    rule='fixed exposure per array in each stage; stop expansion on a constant full known-cohort output at stage end',
                    script=native.sha(Path(__file__)))
    identity=json.loads(json.dumps(definition))
    manifest=out/'inputs.json'
    if manifest.exists():assert read(manifest)==identity
    else:R.write_json(manifest,identity)
    cursor=out/'cursor.json'
    c=read(cursor) if cursor.exists() else None
    pause_at=1000 if '--first-thousand' in sys.argv else None
    if c and pause_at is not None and c['updates']>=pause_at:return
    if c:
        assert c['binding']==identity and native.sha(out/c['file'])==c['sha256']
        state=R.tree_load(out/c['file'],template)
    else:
        state=load_leaves(event/'after.npz',template[0]),load_leaves(event/'adam-after.npz',template[1])
    @jax.jit
    def logit_fn(params,waves,coordinates):
        model=scope['nnx'].merge(scope['gd'],params,scope['rest'])
        features=scope['ut'].get_mag_phase_features(waves,hparams=scope['hp'])
        return R.forward_logits(model,features,coordinates)[0]
    def optimizer_metrics(previous,current):
        (old,)=tuple(v for v in previous if hasattr(v,'mu'))
        (new,)=tuple(v for v in current if hasattr(v,'mu'))
        b1=R.CFG['adamw']['b1']
        previous_head=jax.tree_util.tree_leaves(old.mu['dense_azimuth']['kernel'])[0]
        current_head=jax.tree_util.tree_leaves(new.mu['dense_azimuth']['kernel'])[0]
        delta=(np.asarray(current_head,dtype='f8')-b1*np.asarray(previous_head,dtype='f8'))/(1-b1)
        return dict(optimizer_step=int(new.count),estimated_class_kernel_gradient_l2=np.linalg.norm(delta,axis=0).tolist())
    total=c['updates'] if c else 0
    active=c['active_seconds'] if c else 0.
    history=c['history'] if c else []
    slot=c['slot'] if c else 1
    start=time.monotonic()
    for k,budget in ordered:
        if c and k<c['k']:continue
        inputs=native.Inputs(k)
        local=0;losses=[]
        if c and k==c['k']:
            inputs.restore(c['inputs']);local=c['stage_step'];losses=c['pending_loss']
        elif c:
            inputs.source.bit_generator.state=c['inputs']['source']
            inputs.geometry.bit_generator.state=c['inputs']['geometry']
        fixtures,order=panel(scope,k,pool[600:])
        def save():
            nonlocal slot,c
            slot=1-slot;f=out/f'rolling-{slot}.npz'
            R.tree_save(f,state)
            opt_steps=[int(v.count) for v in state[1] if hasattr(v,'mu')]
            assert opt_steps==[witness['step']+total]
            c=dict(k=k,stage_step=local,updates=total,adam_step=opt_steps[0],sample_exposure=128*total,
                   inputs=inputs.state(),file=f.name,sha256=native.sha(f),slot=slot,binding=identity,
                   history=history,pending_loss=losses,active_seconds=active+time.monotonic()-start)
            R.write_json(cursor,c)
        while local<budget:
            batch=inputs.batch(pool[:600])
            params,adam,cost=scope['step'](*state,*map(jnp.asarray,batch))
            loss=float(cost)
            if not np.isfinite(loss):raise RuntimeError(f'Nonfinite native loss at {total+1}')
            observed=optimizer_metrics(state[1],adam) if (local+1)%1000==0 else None
            state=params,adam;total+=1;local+=1;losses.append(loss)
            if local%1000==0:
                row=dict(k=k,stage_step=local,updates=total,loss=float(np.mean(losses)),optimizer=observed,
                         known=metrics(logit_fn,params,fixtures['known'],order,local==budget))
                if local==budget:
                    row['unseen']=metrics(logit_fn,params,fixtures['unseen'],order,True)
                    row['array_exposures']=inputs.draws.tolist()
                history.append(row);losses=[]
            if local%500==0 or local==1 or stop:save()
            if stop or (pause_at is not None and total>=pause_at):return
        end=out/f'k{k}-endpoint.npz'
        if not end.exists():os.link(out/c['file'],end)
        if k==ordered[-1][0] or np.count_nonzero(history[-1]['known']['class_counts'])==1:
            R.write_json(out/'complete.json',dict(endpoint=str(end),last=history[-1],updates=total,
                stop='schedule complete' if k==4 else 'constant output on known array cohort',strict_change=False))
            return

if __name__=='__main__': run()
