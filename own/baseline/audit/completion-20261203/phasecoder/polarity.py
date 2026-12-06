"""Train the native PhaseCoder frontend with a matched global source-polarity intervention."""
import hashlib
import json
from pathlib import Path
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import minimal as m
from minimal import R,src,np,jax,jnp,nnx,optax

OUT=HERE/'polarity'
STAGES=(([0],m.TWO),([0],m.EIGHT),([0,180],m.TWO),([0,180],m.EIGHT),([0,180,90,270],m.EIGHT))


def main():
    assert jax.default_backend()=='cpu' and R.MIC_LAYOUT=='repeat'
    OUT.mkdir(exist_ok=True)
    hp,graph,init,rest,utils=R.build(R.SMALL,seed=0)
    render=src.renderer()
    train,tr=m.speech(R.train_pool_files(9,900),16)
    dev,dr=m.speech(R.val_pool_files(600),12)
    assert src.read(HERE/'minimal/contexts.json')==dict(train=tr,dev=dr)
    prior=set()
    for name in ('paired-batches/roster.json','unseen/roster.json','warmup/reserved.json'):
        prior.update(Path(r[0]).parts[1] for r in src.read(HERE/name))
    alltest=sorted((R.LIBRI/'test-clean').rglob('*.flac'))
    unused=[p for p in alltest if p.parent.parent.name not in prior]
    # Freeze before loading or evaluating any trained endpoint.
    fresh,hr=m.speech(unused,6) if len({p.parent.parent.name for p in unused})>=6 else m.speech(alltest,6)
    previous_exposure=[Path(r[0]).parts[1] in prior for r in hr]
    roster=dict(train=tr,dev=dr,held=hr,previous_test_speaker=previous_exposure)
    if (OUT/'roster.json').exists(): assert roster==src.read(OUT/'roster.json')
    else: m.save(OUT/'roster.json',roster)
    warm=src.read(HERE/'warmup/result.json')
    assert warm['endpoint_sha256']==R.tb.sha256(HERE/'warmup/endpoint.npz')
    lr=optax.join_schedules([optax.linear_schedule(0.,1e-4,2000),optax.constant_schedule(1e-4)],[2000])
    tx=optax.adamw(lr,**R.CFG['adamw'])
    @jax.jit
    def pred(p,f,g):
        return R.forward_logits(nnx.merge(graph,p,rest),f,g)[0]
    @jax.jit
    def update(p,state,f,g,lab):
        def loss(x):
            az,di,el,_=R.forward_logits(nnx.merge(graph,x,rest),f,g)
            return sum(w*optax.softmax_cross_entropy_with_integer_labels(v,lab[:,i]).mean()
                for i,(v,w) in enumerate(((az,1.),(el,1.),(di,.5))))
        cost,grads=jax.value_and_grad(loss)(p)
        updates,state=tx.update(grads,state,p)
        return optax.apply_updates(p,updates),state,cost
    def score(p,data):
        report={}
        for sign in ('positive','negative'):
            feature=data['f'] if sign=='positive' else data['inverted']
            logits=np.concatenate([np.asarray(pred(p,feature[i:i+8],data['m'][i:i+8])) for i in range(0,len(feature),8)])
            probs=np.asarray(jax.nn.softmax(jnp.asarray(logits))).astype('f8')
            report[sign]=dict(**m.score(logits,data),entropy=float((-probs*np.log(np.maximum(probs,1e-300))).sum(1).mean()))
        return report
    def passed(stats):
        return all(r['acc']>=.90 and r['cell_min']>=.75 for r in stats.values())
    for stage,(yaws,bearings) in enumerate(STAGES):
        dest=OUT/str(stage)
        dest.mkdir(exist_ok=True)
        def make(dry):
            d=m.corpus(dry,m.rings(yaws),bearings,render,hp,utils)
            f,inv=[],[]
            for k in range(0,len(d['w']),8):
                w=d['w'][k:k+8]
                f.append(np.asarray(utils.get_mag_phase_features(w,hparams=hp)))
                inv.append(np.asarray(utils.get_mag_phase_features(-w,hparams=hp)))
            np.testing.assert_array_equal(np.concatenate(f),d['f'])
            d['inverted']=np.concatenate(inv)
            np.testing.assert_allclose(d['f'][...,:4],d['inverted'][...,:4],atol=1e-8,rtol=2e-6)
            assert np.any(d['f'][...,4:]!=d['inverted'][...,4:])
            return d
        data,valid=make(train),make(dev)
        rng=np.random.default_rng(908)
        signs=np.random.default_rng(2026120401)
        cells=np.unique(np.stack([data['array'],data['direction']],axis=1),axis=0)
        deck=[]
        order=[]
        flips=[]
        for _ in range(600):
            while len(deck)<8:
                for a,d in cells[rng.permutation(len(cells))]:
                    deck.append(int(rng.choice(np.flatnonzero((data['array']==a)&(data['direction']==d)))))
            order.append(deck[:8])
            del deck[:8]
            flips.append(signs.permutation([0,0,0,0,1,1,1,1]))
        indices=np.asarray(order,dtype='<i4')
        signed=np.asarray(flips,dtype='u1')
        digest=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
        if stage==0: assert digest(indices)==warm['schedule_sha256']
        binding=dict(code=R.tb.sha256(Path(__file__)),design=R.tb.sha256(HERE/'polarity-registration.md'),
            stage=stage,schedule_indices=digest(indices),schedule_signs=digest(signed),roster=R.tb.sha256(OUT/'roster.json'),
            backend='cpu-fp32',amp=False,sampler_seed=908,sign_seed=2026120401,batch=8,updates=600)
        schedule=dest/'schedule.json'
        if schedule.exists(): assert src.read(schedule)==binding
        else: m.save(schedule,binding)
        endpoint=dest/'result.json'
        ck=dest/'resume.npz'
        if endpoint.exists():
            done=src.read(endpoint)
            assert done['binding']==binding and done['checkpoint_sha256']==R.tb.sha256(ck)
            if done['advance']:continue
            return
        if stage==0 and not (dest/'archived.json').exists():
            base=R.tree_load(HERE/'warmup/endpoint.npz',init)
            stats=score(base,valid)
            assert {k:v for k,v in stats['positive'].items() if k!='entropy'}==warm['panel'][-1]['dev']
            m.save(dest/'archived.json',stats)
        template=(init,tx.init(init),jnp.asarray(0,dtype=jnp.int32))
        p,state,step=R.tree_load(ck,template) if ck.exists() else template
        first=int(step)
        start=time.monotonic()
        for n in range(first,601):
            if n in (0,50,200,400,600):
                path=dest/f'scores-{n}.json'
                if not path.exists():m.save(path,dict(step=n,train=score(p,data),dev=score(p,valid)))
            if n==600: break
            idx=indices[n]
            f=np.where(signed[n,:,None,None,None],data['inverted'][idx],data['f'][idx])
            p,state,l=update(p,state,f,data['m'][idx],data['lab'][idx])
            assert np.isfinite(float(l))
            R.tree_save(ck,(p,state,jnp.asarray(n+1,dtype=jnp.int32)))
            if (n+1)%25==0:
                m.save(dest/'progress.json',dict(step=n+1,next_sample=(n+1)*8,loss=float(l),
                    steps_per_min=(n+1-first)*60/(time.monotonic()-start),evidence=str(ck)))
        last=src.read(dest/'scores-600.json')
        control=(src.read(HERE/'minimal/controls-0.json') if stage==0 else None)
        if control is None or (passed(last['train']) and passed(last['dev'])):
            load,cfg,_,_=R.import_official()
            large=load.load_model(checkpoint_path=R.tb.CKPT,hparams=cfg.HParams())
            control=m.controls(valid,large,hp)
        ok=passed(last['train']) and passed(last['dev']) and control['release']['forced_acc']>=.90 and control['observer_hits']/control['observer_n']>=.95
        hold=None
        if ok:
            ds=make(fresh)
            physical=m.controls(ds,large,hp)
            hold=score(p,ds)
            ok=not any(previous_exposure) and passed(hold) and physical['release']['forced_acc']>=.90 and physical['observer_hits']/physical['observer_n']>=.95
        m.save(endpoint,dict(binding=binding,checkpoint_sha256=R.tb.sha256(ck),formal_steps=0,step=600,
            training=last['train'],dev=last['dev'],holdout=hold,control=control,advance=ok))
        if not ok: return

if __name__=='__main__':
    main()
