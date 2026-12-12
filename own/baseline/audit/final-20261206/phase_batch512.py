"""Measure batch-size effects at both a matched sample count and a matched update count."""
from pathlib import Path
import signal,sys,time,json
import jax
import jax.numpy as jnp
import numpy as np
import optax
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
import phase_transition_state as packed
from lease import lease_end,room_for_checkpoint
R=P.R
stop=False
def request_stop(*_):
    global stop
    stop=True
def main():
    arm=sys.argv[1] if len(sys.argv)>1 else 'carry'
    assert arm in ('carry','moments_zero','paper_lr')
    out=P.OUT/'transition-batch512' if arm=='carry' else P.OUT/'batch512-optimizer'/arm
    out.mkdir(exist_ok=True,parents=True)
    if (out/'endpoint.json').exists():return
    if not room_for_checkpoint(out,20_000_000):raise SystemExit(75)
    end=lease_end();tick=time.time()
    s,template=P.native.setup()
    pool=R.load_pool(R.train_pool_files(9,900))
    c=packed.read(out)
    initial=P.starting_streams(pool[:600])
    params,st=R.tree_load(out/'state.npz' if c else P.PARENT,template)
    if arm=='moments_zero' and not c:
        st=tuple(v._replace(mu=jax.tree.map(jnp.zeros_like,v.mu),nu=jax.tree.map(jnp.zeros_like,v.nu))
                 if hasattr(v,'mu') else v for v in st)
    if arm=='paper_lr':
        schedule=optax.warmup_cosine_decay_schedule(0.,1e-4,2000,1500000,1e-5)
        s['tx']=optax.adamw(schedule,**R.CFG['adamw'])
    src,geo=(P.generator((c or initial)[k]) for k in ('source','geometry'))
    previous=P.read(P.OUT/'carry/cursor.json')
    i=c['updates'] if c else 0
    history=c['history'] if c else []
    training=c['training_seconds'] if c else 0.
    probe_seconds=c['probe_seconds'] if c else 0.
    first=dict(c['first']) if c else dict(micro128=None,global512=None)
    matched=c['matched_streams'] if c else False
    @jax.jit
    def gradients(p,spc,dist,mpe,labels):
        w=s['render'](spc,dist)
        loss,g=jax.value_and_grad(s['loss_fn'])(p,w,mpe,labels)
        return w,loss,g
    @jax.jit
    def apply(p,state,g):
        upd,new=s['tx'].update(g,state,p)
        return optax.apply_updates(p,upd),new
    @jax.jit
    def logits(p,w,mpe):
        m=s['nnx'].merge(s['gd'],p,s['rest'])
        return R.forward_logits(m,s['ut'].get_mag_phase_features(w,hparams=s['hp']),mpe)[0]
    @jax.jit
    def obs(p,w,mpe,lab):
        z=logits(p,w,mpe);hist=jnp.bincount(z.argmax(1),length=z.shape[1])
        return hist,z[jnp.arange(len(lab)),lab].mean(),z[:,hist.argmax()].mean()
    def duration(kind,t):
        with (out/'timing.jsonl').open('a') as f:print(json.dumps(dict(kind=kind,start=t,end=time.time(),step=i)),file=f)
    dev_rng=np.random.default_rng(1671206)
    mic=P.G._gate3d_microphones(dev_rng,512,4)
    sp,dist,mpe,lab,truth=P.G._gate3d_source_scene(dev_rng,mic,pool[:600],R.grids())
    dev=(np.asarray(s['render'](sp,dist)),mpe,lab[:,0],truth)
    rr=np.random.default_rng(5);order=(np.arange(4)[None,:]-rr.integers(1,4,512)[:,None])%4
    duration('initialization',tick)
    assert next(int(x.count) for x in st if hasattr(x,'mu'))==98656+i
    trace=[]
    def save():
        t=time.time()
        if trace:
            start=trace[0][0]
            with (out/f'updates-{start:04d}-{i:04d}.npz').open('wb') as f:
                np.savez_compressed(f,step=np.array([r[0] for r in trace]),hist=np.array([r[1] for r in trace],dtype=np.uint16),
                    loss=np.array([r[2] for r in trace]),correct=np.array([r[3] for r in trace]),dominant=np.array([r[4] for r in trace]))
            trace.clear()
        packed.write(out,(params,st),dict(updates=i,adam=98656+i,exposures=i*512,file='state.npz',source=src.bit_generator.state,
             geometry=geo.bit_generator.state,first=first,history=history,training_seconds=training,probe_seconds=probe_seconds,matched_streams=matched),R)
        duration('checkpoint',t)
    while i<4000:
        if stop or end-time.monotonic()<15:
            save();return
        if i%100==0 and not room_for_checkpoint(out,20_000_000):raise SystemExit(75)
        t=time.monotonic();agg=None;samples=[];losses=[]
        for micro in range(4):
            # The RIR/source RNG advances in the same 128-example primitive as the carried-Adam control.
            mics=P.G._gate3d_microphones(geo,128,4)
            batch=P.G._gate3d_source_scene(src,mics,pool[:600],R.grids())[:4]
            spc,dist,coords,labs=map(jnp.asarray,batch)
            w,loss,g=gradients(params,spc,dist,coords,labs)
            agg=g if agg is None else jax.tree_util.tree_map(jnp.add,agg,g)
            samples.append((w,coords,labs[:,0]));losses.append(loss)
        old=params
        g=jax.tree_util.tree_map(lambda z:z*.25,agg)
        params,st=apply(params,st,g);jax.block_until_ready(st);i+=1
        training+=time.monotonic()-t
        t=time.monotonic()
        observed=[jax.device_get(obs(params,*sample)) for sample in samples]
        h=np.asarray([v[0] for v in observed])
        for j,hist in enumerate(h):
            if first['micro128'] is None and int(hist.max())==128:first['micro128']=dict(update=i,micro=j,cls=int(hist.argmax()))
        full=h.sum(0)
        if first['global512'] is None and int(full.max())==512:first['global512']=dict(update=i,cls=int(full.argmax()))
        trace.append((i,h,float(np.mean(losses)),float(np.mean([v[1] for v in observed])),float(np.mean([v[2] for v in observed]))))
        if i in (1,100,250,500,1000,2000,3000,4000):
            w,coords,labels=samples[0]
            az=logits(params,w,coords);permuted=logits(params,w,jnp.roll(coords,1,axis=1))
            value=lambda t:jax.tree.leaves(t['dense_azimuth']['kernel'])[0]
            adam=next(v for v in st if hasattr(v,'mu'))
            metrics=P.base.metrics(logits,params,dev,order,True)
            history.append(dict(step=i,development=metrics,azimuth_gradient_norm=float(jnp.linalg.norm(value(g))),
                azimuth_mu_norm=float(jnp.linalg.norm(value(adam.mu))),azimuth_nu_norm=float(jnp.linalg.norm(value(adam.nu))),
                azimuth_update_norm=float(jnp.linalg.norm(value(params)-value(old))),geometry_logit_mae=float(jnp.abs(az-permuted).mean())))
        if i==1000:
            matched=src.bit_generator.state==previous['source'] and geo.bit_generator.state==previous['geometry']
            assert matched,'source/geometry RNG differs at matched exposure'
        probe_seconds+=time.monotonic()-t
        if i%100==0 or i==1:save()
    t=time.time()
    panel,order=P.base.panel(s,4,pool[600:])
    independent=P.base.metrics(logits,params,panel['unseen'],order,True)
    if arm!='carry':
        baseline=P.read(P.OUT/'transition-batch512/cursor.json')
        assert src.bit_generator.state==baseline['source'] and geo.bit_generator.state==baseline['geometry']
    R.write_json(out/'endpoint.json',dict(arm=arm,updates=i,exposure=512*i,first=first,matched_prefix=matched,unseen=independent,
        official_updates=0,comparison_carry='carry/endpoint.json',no_new_gate=True))
    duration('terminal_evaluation',t)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,request_stop)
    main()
