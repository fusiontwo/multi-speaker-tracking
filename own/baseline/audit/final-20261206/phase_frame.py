"""One diagnostic matched to the native 24k endpoint. Change only the yaw coordinate frame."""
import json
import signal
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase as P
import phase_transition_state as packed
from phase_pairs import rotate
from lease import lease_end,room_for_checkpoint

out=P.OUT/'array-frame'
stopping=False
def stop(*_):
    global stopping
    stopping=True

def timer(event,start):
    with (out/'timing.jsonl').open('a') as f:
        print(json.dumps(dict(event=event,start=start,end=time.time())),file=f)

def local(m,truth,grid):
    yaw=10*np.rint(np.rad2deg(np.arctan2(m[:,0,1],m[:,0,0]))/10)
    bearing=(truth-yaw+180)%360-180
    mic=rotate(m,np.deg2rad(-yaw))
    label=np.abs(bearing[:,None]-grid[None,:]).argmin(1)
    return P.R.mpe_batch(mic).astype('f4'),bearing,label,yaw

def run():
    out.mkdir(exist_ok=True)
    if (out/'endpoint.json').exists():return
    end=lease_end()
    start=time.time()
    parent=P.OUT/'geometry-curriculum'
    original=P.read(parent/'cursor.json')
    assert original['adam_step']==118656
    scope,template=P.native.setup()
    jax.config.update('jax_compilation_cache_dir',str(P.R.OUT/'jax-cache'))
    pool=P.R.load_pool(P.R.train_pool_files(9,900))
    grids=P.R.grids()
    @jax.jit
    def logits(params,wav,xyz):
        model=scope['nnx'].merge(scope['gd'],params,scope['rest'])
        return P.R.forward_logits(model,scope['ut'].get_mag_phase_features(wav,hparams=scope['hp']),xyz)[0]
    def scene(src,geo,n,voices):
        m=P.G._gate3d_microphones(geo,n,4)
        x,dist,z,l,a=P.G._gate3d_source_scene(src,m,voices,grids)
        local_z,bearing,label,yaw=local(m,a,grids[0])
        return x,dist,z,l,a,local_z,bearing,label,yaw
    def panel(values):
        x,dist,z,l,a,local_z,bearing,label,yaw=values
        waves=np.asarray(scope['render'](x,dist))
        return (waves,z,l[:,0],a),(waves,local_z,label,bearing),yaw
    dev_world,dev_local,dev_yaw=panel(scene(np.random.default_rng(91090),np.random.default_rng(88738),512,pool[:600]))
    oo=np.random.default_rng(5)
    order=(np.arange(4)[None,:]-oo.integers(1,4,512)[:,None])%4
    def score(params,p,yaw=None):
        v=P.base.metrics(logits,params,p,order,True)
        if yaw is not None:
            wav,z,lab,bearing=p
            raw=np.concatenate([np.asarray(logits(params,wav[i:i+128],z[i:i+128])) for i in range(0,len(bearing),128)])
            deg=grids[0][raw[:,:P.R.NO_AZ].argmax(1)]
            err=np.abs((deg+yaw-(bearing+yaw)+180)%360-180)
            assert abs(err.mean()-v['mae'])<1e-8 and int((err<=10).sum())==v['hits10']
        return v
    c=packed.read(out)
    state=P.R.tree_load(out/'state.npz' if c else parent/'channel_order-endpoint.npz',template)
    src=P.generator((c or original)['source']);geo=P.generator((c or original)['geometry'])
    i=c['updates'] if c else 0
    sec=c['train_seconds'] if c else 0
    timer('initialization',start)
    if not (out/'development-initial.json').exists():
        start=time.time()
        rows={}
        for name,params in [('continuous',P.R.tree_load(P.PARENT,template)[0]),('curriculum',state[0])]:
            rows[name]=dict(world=score(params,dev_world),local=score(params,dev_local,dev_yaw))
        P.R.write_json(out/'development-initial.json',rows)
        timer('development',start)
    while i<4000:
        if stopping or end-time.monotonic()<12:return
        if not room_for_checkpoint(out,20_000_000):raise SystemExit(75)
        hist=[]
        epoch=time.time()
        while not hist or i%250:
            x,dist,_,lab,_,local_z,_,label,_=scene(src,geo,128,pool[:600])
            lab[:,0]=label
            params,adam,loss=scope['step'](*state,*map(jnp.asarray,(x,dist,local_z,lab)))
            value=float(loss)
            if not np.isfinite(value):raise ValueError(value)
            state=params,adam;i+=1;hist.append(value)
            if stopping or end-time.monotonic()<12 or i==4000:break
        sec+=time.time()-epoch
        timer('training',epoch)
        start=time.time()
        adam_step=next(int(v.count) for v in state[1] if hasattr(v,'mu'))
        assert adam_step==118656+i
        packed.write(out,state,dict(updates=i,adam_step=adam_step,source=src.bit_generator.state,geometry=geo.bit_generator.state,train_seconds=sec,exposure=128*i,file='state.npz'),P.R)
        timer('checkpoint',start)
        start=time.time()
        P.R.write_json(out/f'dev-{i:04}.json',dict(updates=i,training_loss=float(np.mean(hist)),metrics=score(state[0],dev_local,dev_yaw)))
        timer('development',start)
    reference=P.read(P.OUT/'matched-transfer-24k/cursor.json')
    assert src.bit_generator.state==reference['source'] and geo.bit_generator.state==reference['geometry']
    start=time.time()
    # The original independent roster consumes microphone draws then uses that same RNG for sources.
    roster=np.random.default_rng(999)
    world,loc,yaw=panel(scene(roster,roster,512,pool[600:]))
    test=score(state[0],loc,yaw)
    P.R.write_json(out/'endpoint.json',dict(diagnostic=True,matched_samples=True,unseen=test,development=P.read(out/'dev-4000.json'),adam=adam_step))
    timer('unseen',start)

if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    run()
