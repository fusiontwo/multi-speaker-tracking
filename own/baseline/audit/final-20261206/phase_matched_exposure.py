"""Complete the 24,000-update geometry transfer comparison at the original collapsed endpoint's exposure."""
from pathlib import Path
import json
import signal
import sys
import time
import jax
import jax.numpy as jnp
import numpy as np

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
from lease import lease_end,room_for_checkpoint
out=P.OUT/'matched-transfer-24k'
out.mkdir(exist_ok=True)
stop=False
def stop_at_save(*_):
    global stop
    stop=True
def timer(event,at):
    with (out/'timing.jsonl').open('a') as f:print(json.dumps(dict(event=event,start=at,end=time.time())),file=f)
def run():
    if (out/'comparison.json').exists():return
    end=lease_end()
    t=time.time()
    orig=P.OUT/'geometry-curriculum'
    parent=P.read(orig/'cursor.json')
    assert parent['adam_step']==118656
    scope,template=P.native.setup()
    jax.config.update('jax_compilation_cache_dir',str(P.R.OUT/'jax-cache'))
    cp=out/'cursor.json'
    c=P.read(cp) if cp.exists() else None
    params,adam=P.R.tree_load(out/c['file'] if c else orig/'channel_order-endpoint.npz',template)
    src=P.generator((c or parent)['source']);geo=P.generator((c or parent)['geometry'])
    pool=P.R.load_pool(P.R.train_pool_files(9,900))
    panels,order=P.base.panel(scope,4,pool[600:])
    grids=P.R.grids()
    @jax.jit
    def predict(p,w,xyz):
        return P.R.forward_logits(scope['nnx'].merge(scope['gd'],p,scope['rest']),scope['ut'].get_mag_phase_features(w,hparams=scope['hp']),xyz)[0]
    def batch(s,g,size,voices):
        return P.G._gate3d_source_scene(s,P.G._gate3d_microphones(g,size,4),voices,grids)
    x,m,z,l,a=batch(np.random.default_rng(91090),np.random.default_rng(88738),512,pool[:600])
    dev=np.asarray(scope['render'](x,m)),z,l[:,0],a
    sec=c['train_seconds'] if c else 0.
    i=c['updates'] if c else 0
    last=c['file'] if c else 'state-1.npz'
    timer('initialization',t)
    while i<4000:
        if stop or end-time.monotonic()<12:return
        if not room_for_checkpoint(out,19_000_000):raise SystemExit(75)
        history=[]
        while i<4000 and (not history or i%250) and not stop:
            tick=time.monotonic()
            values=batch(src,geo,128,pool[:600])[:4]
            params,adam,v=scope['step'](params,adam,*map(jnp.asarray,values))
            loss=float(v)
            i+=1;sec+=time.monotonic()-tick
            history.append(loss)
            if end-time.monotonic()<12:break
        if not history:return
        t=time.time()
        last='state-0.npz' if last=='state-1.npz' else 'state-1.npz'
        P.R.tree_save(out/last,(params,adam))
        count=next(int(v.count) for v in adam if hasattr(v,'mu'))
        assert count==118656+i
        P.R.write_json(cp,dict(updates=i,adam_step=count,train_seconds=sec,additional_exposure=128*i,file=last,
            source=src.bit_generator.state,geometry=geo.bit_generator.state))
        timer('checkpoint',t)
        t=time.time()
        v=P.base.metrics(predict,params,dev,order,True)
        P.R.write_json(out/f'development-{i:04}.json',dict(step=i,loss=float(np.mean(history)),development=v))
        timer('development',t)
    t=time.time()
    test=P.base.metrics(predict,params,panels['unseen'],order,True)
    P.R.write_json(out/'comparison.json',dict(parent_adam=98656,final_adam=122656,updates_since_continuous=24000,
        cumulative_comparison_exposure=24000*128,extra_since_curriculum=4000,endpoint=last,unseen=test,
        replay_branch='prior native arbitrary-array final Adam 122656',development=P.read(out/'development-4000.json'),
        fixed_endpoint_basis='same update count and sample exposure as the preserved original collapsed branch'))
    timer('unseen',t)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop_at_save)
    run()
