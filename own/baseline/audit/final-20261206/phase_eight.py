"""Hold eight input slots fixed and introduce only the separation of four microphone pairs."""
from pathlib import Path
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
from phase_room_audio import RoomAudio
from lease import lease_end,room_for_checkpoint

R=P.R
stop=False
def request_stop(*_):
    global stop
    stop=True
def run(name):
    assert name in ('all_eight','split_pairs')
    folder=P.OUT/'eight-training'/name
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'development.json').exists():return
    if not room_for_checkpoint(folder,20_000_000):raise SystemExit(75)
    deadline=lease_end()
    t=time.time()
    hp,gd,params,rest,ut=R.build(R.SMALL,seed=0)
    fn=R.make_fns(gd,rest,hp,ut)
    room=RoomAudio(P,fn,route_auxiliary=True)
    win=P.G.ring_window(n=100)
    voices=R.load_pool(R.train_pool_files(11,1500))
    val,tag=R.build_val(fn,None)
    ref=R.Window();ref.shards={0:R.load_shard(R.VALBANK)}
    ref.keys=[0];ref.counts=[len(ref.shards[0]['length'])]
    dev_voices=R.load_pool(R.val_pool_files())
    dev=[]
    test_rng=np.random.default_rng([R.SEED_VAL,8,0])
    for _ in range(4):
        b=R.assemble(test_rng,8,128,ref,dev_voices,None)
        dev.append((room.direct(b),b['mpe'],b['lab'],b['truth'],b['keep_s'].astype(bool)))
    sched=optax.join_schedules([optax.linear_schedule(0.,1e-4,2000),optax.constant_schedule(1e-4)],[2000])
    tx=optax.adamw(sched,**R.CFG['adamw'])
    base=P.OUT/'transition-controls/azimuth-trunk'
    c=packed.read(folder)
    parent=packed.read(base)
    path=(folder if c else base)/'state.npz'
    params,st=R.tree_load(path,(params,tx.init(params)))
    rng=np.random.default_rng();rng.bit_generator.state=(c or parent)['sampler']
    i=c['updates'] if c else 0
    elapsed=c['training_seconds'] if c else 0.
    history=c['history'] if c else []
    origin=119656
    assert int(next(x.count for x in st if hasattr(x,'mu')))==origin+i
    def duration(kind,t0):
        with (folder/'timing.jsonl').open('a') as f:
            import json
            print(json.dumps(dict(kind=kind,start=t0,end=time.time(),updates=i)),file=f)
    duration('initialization',t)
    @jax.jit
    def optimize(p,state,g):
        changes,s=tx.update(g,state,p)
        return optax.apply_updates(p,changes),s
    def save():
        t0=time.time()
        cursor=dict(updates=i,adam=origin+i,file='state.npz',exposures=i*512,sampler=rng.bit_generator.state,
                    training_seconds=elapsed,history=history,val_wave_sha256=tag,parent=str(base/'state.npz'))
        packed.write(folder,(params,st),cursor,R);duration('checkpoint',t0)
    def assess():
        t0=time.time()
        general=P.G.eval_gate4(fn,params,val)
        errors=[]
        for wave,mpe,lab,truth,m in dev:
            pred=np.asarray(fn['eval_wave'](params,wave,mpe,lab)[4])[m]
            errors.extend(R.circ(R.grids()[0][pred],truth[m,0]))
        errors=np.array(errors)
        out=dict(step=i,n=len(errors),direct8_acc10=float(100*np.mean(errors<=10)),direct8_mae=float(errors.mean()),
                 native_room8=general['per_C'][8],native_room_all_acc10=general['acc10'])
        history.append(out);duration('development',t0)
    while True:
        if i in (0,250,500,1000,1500,2000) and (not history or history[-1]['step']!=i):
            # Both arms start with exactly the same model and development set.
            baseline=folder.parent/'all_eight/cursor.json'
            if i==0 and name=='split_pairs' and baseline.is_file():
                history.append(P.read(baseline)['history'][0])
            else:assess()
            save()
        if i>=2000:break
        if stop or deadline-time.monotonic()<14:save();return
        if i%100==0 and not room_for_checkpoint(folder,20_000_000):raise SystemExit(75)
        t0=time.monotonic()
        agg=None
        fraction=1. if name=='all_eight' else float(np.clip((i+1-500)/1000,0.,1.))
        for _ in range(4):
            b=R.assemble(rng,8,128,win,voices,None)
            if fraction<1:
                m=b['mics'];mid=(m[:,:4]+m[:,4:])*.5
                centre=np.tile(mid,(1,2,1))
                coords=centre+(m-centre)*fraction
                # Moving both microphones symmetrically keeps the acoustic source
                # and array centroid, hence the native az/el/range label, fixed.
                assert np.max(np.abs(coords.mean(1)-m.mean(1)))<1e-6
                b['mics']=coords;b['mpe']=R.mpe_batch(coords).astype('f4')
            loss,g=room.grad_wave(params,room.direct(b),jnp.asarray(b['mpe']),jnp.asarray(b['lab']),jnp.float32(0.))
            agg=g if agg is None else jax.tree_util.tree_map(jnp.add,agg,g)
        params,st=optimize(params,st,jax.tree_util.tree_map(lambda v:v*.25,agg))
        jax.block_until_ready(st);elapsed+=time.monotonic()-t0;i+=1
        if i%100==0 and i not in (500,1000,1500,2000):save()
    R.write_json(folder/'development.json',dict(arm=name,updates=i,history=history,official_updates=0,
                diagnostic_only=True,global_batch=512,full_native_transformer=True))
if __name__=='__main__':
    signal.signal(signal.SIGTERM,request_stop)
    run(sys.argv[1])
