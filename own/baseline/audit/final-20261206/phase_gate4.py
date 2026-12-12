"""Run the two registered Gate 4 arms, saving native Adam and sampler at lease boundaries."""
import json
from pathlib import Path
import signal
import sys
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
import phase as P
from lease import lease_end,room_for_checkpoint
R=P.R
gate=P.G
arm=sys.argv[1]
controls=('slower-step','delay-elevation','azimuth-trunk','ramp-elevation-joint','ramp-elevation-routed','ramp-distance-joint','ramp-distance-routed')
diagnostic=arm in controls
transfer=arm=='repeat-acoustic-routed'
compact=diagnostic or transfer
assert compact or arm in ('tile','repeat','repeat-recovered','repeat-acoustic')
layout='tile' if arm=='tile' else 'repeat'
name='G4-'+arm
limit=1000 if diagnostic else 6000
out=P.OUT/('transition-controls' if diagnostic else 'registered-gate4')/arm
out.mkdir(exist_ok=True,parents=True)
end=lease_end()
stopping=False
def request_stop(*_):
    global stopping
    stopping=True
def timer(kind,t,**kw):
    with (out/'timing.jsonl').open('a') as f:print(json.dumps(dict(kind=kind,start=t,end=time.time(),**kw)),file=f)
def run():
    if (out/('comparison.json' if diagnostic else 'decision.json')).exists():return
    if not room_for_checkpoint(out,20_000_000):raise SystemExit(75)
    start=time.time()
    R.MIC_LAYOUT=layout
    jax.config.update('jax_compilation_cache_dir',str(R.OUT/'jax-cache'))
    hp,gd,params,rest,ut=R.build(R.SMALL,seed=0)
    fns=R.make_fns(gd,rest,hp,ut)
    win=gate.ring_window(n=100)
    pool=R.load_pool(R.train_pool_files(11,1500))
    vs,wave_sha=R.build_val(fns,None)
    lr=1e-5 if arm=='slower-step' else 1e-4
    sched=optax.join_schedules([optax.linear_schedule(0.,lr,2000),optax.constant_schedule(lr)],[2000])
    tx=optax.adamw(sched,**R.CFG['adamw'])
    st=tx.init(params)
    @jax.jit
    def update(params,st,grads):
        upd,st=tx.update(grads,st,params)
        return optax.apply_updates(params,upd),st
    rng=np.random.default_rng([R.SEED_TRAIN,4,0])
    cp=out/'cursor.json'
    if compact:
        import phase_transition_state as packed
        c=packed.read(out)
    else:c=P.read(cp) if cp.exists() else None
    origin=118656 if diagnostic or arm in ('repeat-recovered','repeat-acoustic') else 0
    if transfer:origin=119656
    if origin and not c:
        parent=P.OUT/'geometry-curriculum/channel_order-endpoint.npz'
        if transfer:
            base=P.OUT/'transition-controls/azimuth-trunk'
            parent=base/'state.npz'
            rng.bit_generator.state=packed.read(base)['sampler']
        params,parent_adam=R.tree_load(parent,(params,st))
        # Retain moment values and their count. Match the registered LR per new update.
        assert next(int(v.count) for v in parent_adam if hasattr(v,'mu'))==origin
        st=tuple(v if hasattr(v,'mu') else fresh for v,fresh in zip(parent_adam,st))
    if c:
        assert c['layout']==layout and c['val_wave_sha256']==wave_sha
        params,st=R.tree_load(out/c['file'],(params,st))
        rng.bit_generator.state=c['sampler']
    i=c['updates'] if c else 0
    slot=c['slot'] if c else 1
    train_seconds=c['training_seconds'] if c else 0.
    hist=c['history'] if c else []
    assert R.CFG['accumulation']==4 and R.CFG['micro_batch']==128
    room=None
    if compact or arm=='repeat-acoustic':
        from phase_room_audio import RoomAudio
        room=RoomAudio(P,fns,elevation_scale=0. if arm=='delay-elevation' else 1.,route_auxiliary=transfer or arm in ('azimuth-trunk','ramp-elevation-routed','ramp-distance-routed'),routed_transfer=transfer,elevation_ramp=arm.startswith('ramp-elevation-'),distance_ramp=arm.startswith('ramp-distance-'))
    timer('initialization',start)
    if diagnostic and not (out.parent/'first-shared-gradients.json').exists():
        assert i==0
        tick=time.time()
        R.write_json(out.parent/'first-shared-gradients.json',room.shared_head_gradients(params,rng.bit_generator.state,win,pool))
        timer('objective_probe',tick)
    if diagnostic and not (out.parent/'first-label-groups.json').exists():
        assert i==0
        tick=time.time()
        R.write_json(out.parent/'first-label-groups.json',room.first_label_groups(params,rng.bit_generator.state,win,pool))
        timer('label_probe',tick)
    if arm=='repeat-acoustic' and not (out/'paired-acoustics.json').exists():
        assert i==0
        tick=time.time()
        native=P.read(out.parent/'recovered-development.json')
        assert native['val_wave_sha256']==wave_sha
        R.write_json(out/'paired-acoustics.json',dict(anechoic=room.acoustic_probe(params),reverberant=native['native'],
            same_speech_rooms_microphones_directions_and_dropouts=True))
        timer('acoustics_comparison',tick)
    if arm=='repeat' and not (out.parent/'recovered-development.json').is_file():
        t=time.time()
        parent=P.OUT/'geometry-curriculum/channel_order-endpoint.npz'
        recovered,_=R.tree_load(parent,(params,st))
        normal=gate.eval_gate4(fns,recovered,vs)
        swapped=gate.eval_gate4(fns,recovered,vs,permute=True)
        R.write_json(out.parent/'recovered-development.json',dict(checkpoint=str(parent),native=normal,permuted=swapped,
            val_wave_sha256=wave_sha,formal_gate=False))
        del recovered
        timer('recovered_development',t)
    def save():
        nonlocal slot
        t=time.time()
        slot=1-slot
        filename='state.npz' if compact else f'state-{slot}.npz'
        if not compact:R.tree_save(out/filename,(params,st))
        adam=next(int(v.count) for v in st if hasattr(v,'mu'))
        assert adam==origin+i
        cursor=dict(updates=i,adam=adam,exposures=512*i,file=filename,slot=slot,layout=layout,
            sampler=rng.bit_generator.state,history=hist,training_seconds=train_seconds,val_wave_sha256=wave_sha)
        if compact:packed.write(out,(params,st),cursor,R)
        else:R.write_json(cp,cursor)
        timer('checkpoint',t,step=i)
    while True:
        if i%1000==0 and (not hist or hist[-1]['step']!=i):
            t=time.time()
            if diagnostic and not i:
                ref=P.read(P.OUT/'registered-gate4/repeat-acoustic/cursor.json')
                assert ref['val_wave_sha256']==wave_sha
                e=ref['history'][0]
            else:e=gate.eval_gate4(fns,params,vs)
            row=dict(e,step=i,seconds=round(time.time()-start,1))
            if room and i:
                row['direct_four']=room.trace_four(params,vs['clean'][4])
            if i==limit and not diagnostic:row['permuted_coordinates']=gate.eval_gate4(fns,params,vs,permute=True)
            hist.append(row)
            timer('development',t,step=i)
            save()
        if i==limit:break
        if stopping or end-time.monotonic()<14:
            save()
            return
        if i%100==0 and not room_for_checkpoint(out,20_000_000):raise SystemExit(75)
        t=time.monotonic()
        grads=None
        for micro in range(R.CFG['accumulation']):
            if room:
                loss,g=room.gradient(params,rng,i+1,micro,win,pool)
            else:
                mb=R.assemble(rng,int(rng.integers(3,9)),R.CFG['micro_batch'],win,pool,None)
                loss,g=fns['grad_step'](params,R.to_device(mb))
            grads=g if grads is None else jax.tree_util.tree_map(lambda a,b:a+b,grads,g)
        grads=jax.tree_util.tree_map(lambda a:a/R.CFG['accumulation'],grads)
        params,st=update(params,st,grads)
        jax.block_until_ready(st)
        train_seconds+=time.monotonic()-t;i+=1
        if i==1 or (i%250==0 and i%1000):save()
    if diagnostic:
        reference=P.read(P.OUT/'registered-gate4/repeat-acoustic/cursor.json')
        if arm in ('ramp-elevation-routed','ramp-distance-routed'):reference=P.read(P.OUT/'transition-controls/azimuth-trunk/cursor.json')
        if arm.startswith(('ramp-elevation-','ramp-distance-')):
            other=P.read(P.OUT/'transition-controls/azimuth-trunk/cursor.json')
            assert rng.bit_generator.state==other['sampler']
        control=next(row for row in reference['history'] if row['step']==limit)
        R.write_json(out/'comparison.json',dict(arm=arm,updates=i,parent_adam=origin,full_batch=512,
            baseline=control,intervention=hist[-1],formal_gate=False,official_updates=0))
        return
    final=hist[-1];mid=next(v for v in hist if v['step']==2000)
    criteria=dict(wilson=final['acc10_ci95'][0]>10,improvement=final['acc10']>=mid['acc10']+5,
        classes=final['classes_predicted']>=30 and final['top_class_share']<.15,
        misaligned_drop=final['acc10']-final['permuted_coordinates']['acc10']>=5)
    canonical=gate.G/'gate4.json'
    all_runs=P.read(canonical) if canonical.exists() else {}
    payload=dict(config=dict(layout=layout,steps=limit,eval_every=1000,initial_adam=origin),val_wave_sha256=wave_sha,history=hist,
        peak_gpu_bytes=(jax.devices()[0].memory_stats() or {}).get('peak_bytes_in_use'),training_rooms=int(sum(win.counts)//2))
    assert payload['training_rooms']==2752 and final['n']==2912
    all_runs.setdefault('runs',{})[name]=payload
    gate.save('gate4.json',all_runs)
    R.write_json(out/'decision.json',dict(arm=name,criteria=criteria,passed=all(criteria.values()),canonical=str(canonical)))
if __name__=='__main__':
    signal.signal(signal.SIGTERM,request_stop)
    run()
