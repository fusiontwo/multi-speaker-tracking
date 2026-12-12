"""Train the native 1.5M on identical audio with different world-coordinate bearings."""
from pathlib import Path
import json
import signal
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
import phase_transition_state as packed
from lease import lease_end,room_for_checkpoint

out=P.OUT/'rotation-pairs'
limit=4000
stopping=False
def stop(*_):
    global stopping
    stopping=True

def rotate(points,angles):
    co=np.cos(angles)[:,None];sn=np.sin(angles)[:,None]
    x,y,z=np.moveaxis(points,-1,0)
    return np.stack([co*x-sn*y,sn*x+co*y,z],-1)

def run():
    if (out/'done.json').exists():return
    out.mkdir(exist_ok=True)
    deadline=lease_end()
    t=time.time()
    scope,template=P.native.setup()
    jax.config.update('jax_compilation_cache_dir',str(P.R.OUT/'jax-cache'))
    folder=P.OUT/'deform_ordered_3d'
    parent=P.read(folder/'cursor.json')
    checkpoint=folder/parent['file']
    initial=P.R.tree_load(checkpoint,template)
    pool=P.R.load_pool(P.R.train_pool_files(9,900))
    panels,order=P.base.panel(scope,4,pool[600:])
    grids=P.R.grids()
    @jax.jit
    def logits(params,wav,xyz):
        model=scope['nnx'].merge(scope['gd'],params,scope['rest'])
        return P.R.forward_logits(model,scope['ut'].get_mag_phase_features(wav,hparams=scope['hp']),xyz)[0]
    scope['tx']=optax.adamw(optax.constant_schedule(1e-5),**P.R.CFG['adamw'])
    P.native.nested('step',scope)
    pos=np.arange(128);first=pos[:64];second=pos[64:]
    def batch(src,geo,rot):
        m=P.G._gate3d_microphones(geo,128,4)
        dry,dist,coords,labels,az=P.G._gate3d_source_scene(src,m,pool[:600],grids)
        delta=rot.choice([-90,90,180],128)
        m1=rotate(m,np.deg2rad(delta))
        az1=(az+delta+180)%360-180
        labels1=labels.copy()
        labels1[:,0]=np.abs(grids[0][None,:]-az1[:,None]).argmin(1)
        # Rigidly rotating source and array preserves every propagation distance.
        # The render is shared byte for byte across the two physical labels.
        assert np.all(labels1[:,0]!=labels[:,0])
        return (dry,dist,coords,labels),(dry,dist,P.R.mpe_batch(m1).astype('f4'),labels1)
    dr=np.random.default_rng(9933); m=P.G._gate3d_microphones(dr,512,4)
    wave,dist,geo,lab,az=P.G._gate3d_source_scene(dr,m,pool[:600],grids)
    dev=(np.asarray(scope['render'](wave,dist)),geo,lab[:,0],az)
    def timer(event,at,**kw):
        with (out/'timing.jsonl').open('a') as f:print(json.dumps(dict(event=event,start=at,end=time.time(),**kw)),file=f)
    timer('initialization',t)
    for name in ('unpaired','paired'):
        arm=out/name;arm.mkdir(exist_ok=True)
        if (arm/'dev.json').exists():continue
        path=arm/'cursor.json'
        c=packed.read(arm) or (P.read(path) if path.exists() else None)
        state=P.R.tree_load(arm/c['file'],template) if c else initial
        src=P.generator((c or parent)['source']);geo=P.generator((c or parent)['geometry'])
        rot=P.generator(c['rotation']) if c else np.random.default_rng(466211)
        i=c['updates'] if c else 0;slot=c['slot'] if c else 1
        active=c['train_seconds'] if c else 0.
        history=[];losses=[];collapsed=c['first_full_batch_constant'] if c else None
        while i<limit:
            if not losses and (stopping or deadline-time.monotonic()<14):return
            if not losses and not room_for_checkpoint(arm,checkpoint.stat().st_size+524288):raise SystemExit(75)
            t0=time.monotonic()
            a,b=batch(src,geo,rot)
            for half in (0,1):
                left,right=(first,second) if half==0 else (second,first)
                if name=='paired':right=left
                samples=tuple(np.concatenate([x[left],y[right]]) for x,y in zip(a,b))
                p,adam,loss=scope['step'](*state,*map(jnp.asarray,samples))
                losses.append(float(loss));state=p,adam;i+=1
                active+=time.monotonic()-t0
                obs=np.asarray(logits(p,scope['render'](*samples[:2]),samples[2]))
                pred=obs.argmax(1); hist=np.bincount(pred,minlength=obs.shape[1])
                if collapsed is None and hist.max()==128:collapsed=dict(update=i,cls=int(hist.argmax()))
                history.append(dict(update=i,loss=losses[-1],hist=hist.tolist()))
                t0=time.monotonic()
            if not (i==2 or i%250==0 or stopping or deadline-time.monotonic()<14):continue
            tick=time.time();slot=1-slot;file='state.npz'
            P.R.write_json(arm/f'curve-{i:04}.json',history)
            history=[];losses=[]
            step=next(int(v.count) for v in state[1] if hasattr(v,'mu'));assert step==parent['adam_step']+i
            packed.write(arm,state,dict(updates=i,adam_step=step,parent=str(checkpoint),file=file,slot=slot,
                exposure=128*i,independent_acoustic_draws=64*i,source=src.bit_generator.state,geometry=geo.bit_generator.state,
                rotation=rot.bit_generator.state,first_full_batch_constant=collapsed,train_seconds=active),P.R)
            timer('checkpoint',tick,arm=name,step=i)
        tick=time.time()
        P.R.write_json(arm/'dev.json',P.base.metrics(logits,state[0],dev,order,True))
        timer('development',tick,arm=name)
    # Both terminal optimizer states are committed at a fixed budget before opening the comparison.
    for name in ('unpaired','paired'):
        arm=out/name
        c=P.read(arm/'cursor.json')
        assert c['updates']==limit
        if not (arm/'unseen.json').exists():
            tick=time.time()
            state=P.R.tree_load(arm/c['file'],template)
            P.R.write_json(arm/'unseen.json',P.base.metrics(logits,state[0],panels['unseen'],order,True))
            timer('unseen',tick,arm=name)
    P.R.write_json(out/'done.json',dict(parent=str(checkpoint),matched_examples_over_every_two_updates=True,
        updates_each=limit,objective='native three heads',diagnostic=True,official_updates=0))

if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    run()
    if (out/'done.json').is_file():
        import os
        os.execv('/bin/bash',['bash',str(d/'phase_transition.sh')])
