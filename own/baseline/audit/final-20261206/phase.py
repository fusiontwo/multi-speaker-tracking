"""Matched diagnostic branches from the last continuous-yaw checkpoint."""
from copy import deepcopy
import json
from pathlib import Path
import signal
import queue  # Bind the standard library before adding archived experiment paths.
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'followup-20261205'
sys.path.insert(0, str(PREV))
import phase_curriculum as base

R, native = base.R, base.native
G = native.gate
OUT = HERE / 'phase'
PARENT = PREV / 'phase-transfer/continuous_yaw-endpoint.npz'
read = base.read
B = 128
LIMIT = 4000
NAMES = ('carry', 'moments_zero', 'paper_lr', 'yaw', 'spacing', 'jitter', 'two_topologies', 'planar')
stopping = False


def stop(*_):
    global stopping
    stopping = True


def generator(state):
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    return rng


def starting_streams(pool):
    path = OUT / 'transition-streams.json'
    if path.exists():
        return read(path)
    streams = read(PREV / 'phase-curriculum/cursor.json')['inputs']
    src, geo = generator(streams['source']), generator(streams['geometry'])
    # Replay sampler draws only. Yaw weights are the committed endpoint. The
    # source/offset calls mirror _gate3d_source_scene, including the per-file bound.
    for _ in range(12000):
        geo.uniform(0, 2*np.pi, B)
        src.uniform(-180, 180, B)
        src.uniform(1, 3, B)
        for _ in range(B):
            u = pool[int(src.integers(len(pool)))]
            src.integers(0, len(u)-R.FRAME+1)
    state = dict(source=src.bit_generator.state, geometry=geo.bit_generator.state)
    R.write_json(path, state)
    return state


def ordered_array(m):
    # Preserve the identity of the first microphone and only canonicalize its partners.
    phi=np.arctan2(m[:,:,1],m[:,:,0])
    order=np.argsort((phi-phi[:,:1])%(2*np.pi),axis=1)
    return np.take_along_axis(m,order[:,:,None],axis=1)


def microphones(arm, rng, variant, completed=0):
    if arm in ('rehearse','rehearse_low_lr'):
        native_mics=G._gate3d_microphones(rng,B,4)
        yaw=G._gate3d_microphones(None,B,4,geometry_rng=variant,continuous=True)
        stable=variant.random(B)<.75*max(0.,1-(completed+1)/3000.)
        return np.where(stable[:,None,None],yaw,native_mics)
    if arm in ('carry', 'moments_zero', 'paper_lr','low_lr'):
        return G._gate3d_microphones(rng, B, 4)
    if arm in ('ordered_3d','deform_ordered_3d'):
        target=ordered_array(G._gate3d_microphones(rng,B,4))
        if arm=='ordered_3d':
            return target
        az=np.arctan2(target[:,0,1],target[:,0,0])[:,None]+np.arange(4)[None,:]*np.pi/2
        ring=.045*np.stack([np.cos(az),np.sin(az),np.zeros_like(az)],axis=-1)
        weight=min(1.,(completed+1)/(LIMIT//2))
        return ring*(1-weight)+target*weight
    if arm=='planar':
        m=G._gate3d_microphones(rng,B,4)
        m[:,:,2]=0
        return m
    yaw = G._gate3d_microphones(None, B, 4, geometry_rng=rng, continuous=True)
    if arm == 'yaw':
        return yaw
    if arm == 'spacing':
        return yaw * variant.uniform(.75, 1.25, (B,1,1))
    if arm == 'jitter':
        noise = variant.uniform(-.004, .004, yaw.shape)
        noise[:,:,2] = 0
        return yaw + noise - noise.mean(1, keepdims=True)
    if arm == 'two_topologies':
        changed = variant.integers(0,2,B).astype(bool)
        yaw[changed,1] *= .6
        return yaw - yaw.mean(1, keepdims=True)
    raise ValueError(arm)


def timed(event, start, **context):
    with (OUT/'timing.jsonl').open('a') as f:
        print(json.dumps(dict(event=event,start=start,end=time.time(),worker='pfix6' if '--rehearsal' in sys.argv else 'phase6',**context)),file=f)

def run():
    repair='--rehearsal' in sys.argv
    done=OUT/('repair-complete.json' if repair else 'complete.json')
    if done.exists():return
    process_start=time.time()
    assert jax.default_backend() == 'gpu'
    OUT.mkdir(exist_ok=True)
    scope, template = native.setup()
    jax.config.update('jax_compilation_cache_dir',str(R.OUT/'jax-cache'))
    pool = R.load_pool(R.train_pool_files(9,900))
    initial = starting_streams(pool[:600])
    origin = R.tree_load(PARENT, template)
    parent_step = next(int(v.count) for v in origin[1] if hasattr(v,'mu'))
    assert parent_step == 98656
    lr_paper = optax.warmup_cosine_decay_schedule(0.,1e-4,2000,1500000,1e-5)
    tx_paper = optax.adamw(lr_paper, **R.CFG['adamw'])

    @jax.jit
    def forward(params,waves,coords):
        model = scope['nnx'].merge(scope['gd'],params,scope['rest'])
        feat = scope['ut'].get_mag_phase_features(waves,hparams=scope['hp'])
        az, _, _, hidden = R.forward_logits(model,feat,coords)
        return az, hidden

    @jax.jit
    def metrics(params,wav,xyz,targets):
        normal,h = forward(params,wav,xyz)
        changed,hh = forward(params,wav,jnp.roll(xyz,1,axis=1))
        pred = normal.argmax(-1)
        return dict(hist=jnp.bincount(pred,length=normal.shape[1]),
                    correct=normal[jnp.arange(B),targets].mean(),
                    dominant=normal[:,jnp.bincount(pred,length=normal.shape[1]).argmax()].mean(),
                    geom_logit_delta=jnp.mean(jnp.abs(normal-changed)),
                    geom_hidden_delta=jnp.mean(jnp.abs(h-hh)))

    paper_scope={**scope,'tx':tx_paper}
    native.nested('step',paper_scope)
    carried,paper=scope['step'],paper_scope['step']
    if repair:
        low_scope={**scope,'tx':optax.adamw(optax.constant_schedule(1e-5),**R.CFG['adamw'])}
        native.nested('step',low_scope)
        low=low_scope['step']
    @jax.jit
    def az_norms(prev, new, p0, p1):
        def kernel(v):return jax.tree.leaves(v['dense_azimuth']['kernel'])[0]
        a=next(v for v in prev if hasattr(v,'mu'))
        b=next(v for v in new if hasattr(v,'mu'))
        beta=R.CFG['adamw']['b1']
        grad=(kernel(b.mu)-beta*kernel(a.mu))/(1-beta)
        def full_norm(tree):return jnp.sqrt(sum(jnp.vdot(z,z) for z in jax.tree.leaves(tree)))
        head=jnp.stack([jnp.linalg.norm(z) for z in (grad,kernel(b.mu),kernel(b.nu),kernel(p1)-kernel(p0))])
        all_params=jnp.stack([full_norm(b.mu),full_norm(b.nu),full_norm(jax.tree.map(lambda x,y:x-y,p1,p0))])
        return head,all_params
    panel, order = base.panel(scope,4,pool[600:])
    probe_mics=G._gate3d_microphones(np.random.default_rng(771),B,4)
    example=G._gate3d_source_scene(np.random.default_rng(18605),probe_mics,pool[:600],R.grids())[:4]
    sample=tuple(map(jnp.asarray,example))
    carried=carried.lower(*origin,*sample).compile()
    if not repair:paper=paper.lower(*origin,*sample).compile()
    else:low=low.lower(*origin,*sample).compile()
    probe_wave=scope['render'](*sample[:2])
    metrics=metrics.lower(origin[0],probe_wave,sample[2],sample[3][:,0]).compile()
    az_norms=az_norms.lower(origin[1],origin[1],origin[0],origin[0]).compile()
    timed('initialization',process_start)
    sys.path.insert(0,str(HERE))
    from geometry import measure
    from lease import room_for_checkpoint
    finished=[]
    names=('low_lr','rehearse','rehearse_low_lr') if repair else (*NAMES,'ordered_3d','deform_ordered_3d')
    for arm in names:
        if arm in ('ordered_3d','deform_ordered_3d'):
            # Use the observed collapse within training batches. Independent
            # array scores never select this intervention or the checkpoint.
            if read(OUT/'carry/cursor.json')['first_constant'] is None:
                continue
        finished.append(arm)
        folder=OUT/arm
        folder.mkdir(exist_ok=True)
        cp=folder/'cursor.json'
        if (folder/'endpoint.json').exists():
            continue
        c=read(cp) if cp.exists() else None
        state = R.tree_load(folder/c['file'],template) if c else origin
        src,geo=(generator((c or initial)[k]) for k in ('source','geometry'))
        variant=generator(c['variant']) if c else np.random.default_rng(1206)
        if arm=='moments_zero' and c is None:
            state=(state[0],tuple(v._replace(mu=jax.tree.map(jnp.zeros_like,v.mu),nu=jax.tree.map(jnp.zeros_like,v.nu))
                      if hasattr(v,'mu') else v for v in state[1]))
        step_fn = low if arm in ('low_lr','rehearse_low_lr') else paper if arm=='paper_lr' else carried
        i=c['updates'] if c else 0
        first=c['first_constant'] if c else None
        train_seconds=c['train_seconds'] if c else 0.
        # Each commit publishes both the state and all intervening class histograms.
        slot=c['slot'] if c else 1
        rows=[]
        while i < LIMIT:
            if stopping and not rows:
                return
            if not rows and not room_for_checkpoint(folder,PARENT.stat().st_size+524288):
                raise SystemExit(75)
            tick=time.monotonic()
            mics=microphones(arm,geo,variant,i)
            batch=G._gate3d_source_scene(src,mics,pool[:600],R.grids())[:4]
            p,st,loss=step_fn(*state,*map(jnp.asarray,batch))
            loss=float(loss)
            duration=time.monotonic()-tick
            norms=az_norms(state[1],st,state[0],p)
            infer_start=time.monotonic()
            obs=jax.device_get(metrics(p,scope['render'](*batch[:2]),batch[2],batch[3][:,0]))
            infer_seconds=time.monotonic()-infer_start
            train_seconds+=duration
            state=p,st
            i+=1
            hist=obs.pop('hist')
            if first is None and hist.max()==B:
                first=dict(update=i,cls=int(hist.argmax()))
            row=dict(i=i,train_seconds=duration,inference_seconds=infer_seconds,loss=float(loss),hist=hist.tolist(),concentration=float(hist.max()/B),
                     lr=float(lr_paper(parent_step+i-1)) if arm=='paper_lr' else .00001 if arm in ('low_lr','rehearse_low_lr') else .0001,
                     az_grad_mu_nu_update_l2=np.asarray(norms[0]).tolist(),all_parameter_mu_nu_update_l2=np.asarray(norms[1]).tolist(),
                     **{k:float(v) for k,v in obs.items()})
            rows.append(row)
            if not (i==1 or i%250==0 or stopping):
                continue
            slot=1-slot
            file=f'state-{slot}.npz'
            save_start=time.time()
            R.tree_save(folder/file,state)
            R.write_json(folder/f'curve-{i:04}.json',rows)
            rows=[]
            actual=next(int(v.count) for v in st if hasattr(v,'mu'))
            assert actual==parent_step+i
            R.write_json(cp,dict(updates=i,adam_step=actual,sample_exposure=B*i,exposure_since_2656=B*(96000+i),slot=slot,file=file,
                                 source=src.bit_generator.state,geometry=geo.bit_generator.state,
                                 variant=variant.bit_generator.state,first_constant=first,
                                 train_seconds=train_seconds,branch=arm,parent=str(PARENT)))
            timed('checkpoint',save_start,arm=arm,step=i)
            if stopping:
                return
        if arm=='carry':
            probe_start=time.time()
            measure(base,scope,origin[0],probe_mics,pool[:600],OUT/'yaw-geometry.json')
            if not (OUT/'collapsed-geometry.json').exists():
                archived=R.tree_load(PREV/'phase-transfer/arbitrary_array-endpoint.npz',template)
                measure(base,scope,archived[0],probe_mics,pool[:600],OUT/'collapsed-geometry.json')
                del archived
            timed('control_inference',probe_start)
        tick=time.monotonic()
        measure(base,scope,state[0],probe_mics,pool[:600],folder/'geometry.json')
        dev_rng=np.random.default_rng(1671206)
        dev_m=G._gate3d_microphones(dev_rng,512,4)
        dev_dry,dev_dst,dev_coord,dev_labs,dev_az=G._gate3d_source_scene(dev_rng,dev_m,pool[:600],R.grids())
        dev_panel=(np.asarray(scope['render'](dev_dry,dev_dst)),dev_coord,dev_labs[:,0],dev_az)
        dev_metrics=base.metrics(lambda *args: forward(*args)[0],state[0],dev_panel,order,True)
        unseen=base.metrics(lambda *args: forward(*args)[0],state[0],panel['unseen'],order,True)
        # The transition boundary is measured directly on each shape's own
        # development data. The source stream and labels are identical across
        # geometry conditions, including the pre-update parent prediction.
        geo_seed=np.random.default_rng(880319)
        extra=np.random.default_rng(42209)
        dry_seed=np.random.default_rng(899717)
        domain=[]
        for _ in range(4):
            m=microphones(arm,geo_seed,extra,LIMIT)
            dry,dist,coords,lab,truth=G._gate3d_source_scene(dry_seed,m,pool[:600],R.grids())
            domain.append((np.asarray(scope['render'](dry,dist)),coords,lab[:,0],truth))
        domain=tuple(np.concatenate(x) for x in zip(*domain))
        initial_dev=base.metrics(lambda *args:forward(*args)[0],origin[0],domain,order,True)
        terminal_dev=base.metrics(lambda *args:forward(*args)[0],state[0],domain,order,True)
        geometry_path=OUT/f"geometry-{arm}-initial.json"
        if arm not in ('moments_zero','paper_lr'):
            measure(base,scope,origin[0],m,pool[:600],geometry_path)
        ordered=None
        if arm in ('ordered_3d','deform_ordered_3d'):
            # Transform both waveform channels and their geometry together on the
            # identical fixed endpoint cohort, with no use for sampler selection.
            rng=np.random.default_rng(999)
            m=G._gate3d_microphones(rng,512,4)
            ix=np.argsort((np.arctan2(m[:,:,1],m[:,:,0])-np.arctan2(m[:,0,1],m[:,0,0])[:,None])%(2*np.pi),axis=1)
            wav,coord,label,truth=panel['unseen']
            x=np.take_along_axis(wav,ix[:,None,:],axis=2)
            coords=np.take_along_axis(coord,ix[:,:,None],axis=1)
            ordered=base.metrics(lambda *args:forward(*args)[0],state[0],(x,coords,label,truth),order,True)
        R.write_json(folder/'endpoint.json',dict(development=dev_metrics,shape_development_parent=initial_dev,shape_development_endpoint=terminal_dev,unseen=unseen,ordered_unseen=ordered,evaluation_seconds=time.monotonic()-tick,
                                               updates=i,first_constant=first))
    R.write_json(done,dict(branches=finished,updates_per_branch=LIMIT))

if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    run()
