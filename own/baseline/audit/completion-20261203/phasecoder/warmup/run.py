import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import minimal as m
from minimal import jax,jnp,np,optax,nnx,R,src

def main():
    assert jax.default_backend()=='cpu'
    hp,graph,init,rest,utils=R.build(R.SMALL,seed=0)
    render=src.renderer()
    train,train_ids=m.speech(R.train_pool_files(9,900),16)
    dev,dev_ids=m.speech(R.val_pool_files(600),12)
    assert src.read(HERE.parent/'minimal/contexts.json')==dict(train=train_ids,dev=dev_ids)
    excluded={Path(r[0]).parts[1] for name in ['paired-batches/roster.json','unseen/roster.json'] for r in src.read(HERE.parent/name)}
    dry,roster=m.speech([p for p in sorted((R.LIBRI/'test-clean').rglob('*.flac')) if p.parent.parent.name not in excluded],6)
    m.save(HERE/'reserved.json',roster)
    ds=lambda w:m.corpus(w,m.rings([0]),m.TWO,render,hp,utils)
    data,valid=ds(train),ds(dev)
    @jax.jit
    def predict(p,f,g):
        return R.forward_logits(nnx.merge(graph,p,rest),f,g)[0]
    def evaluate(p,s):
        az=np.concatenate([np.asarray(predict(p,s['f'][k:k+8],s['m'][k:k+8])) for k in range(0,len(s['f']),8)])
        return m.score(az,s)
    rng=np.random.default_rng(908)
    group=np.unique(np.stack([data['array'],data['direction']],axis=1),axis=0)
    deck=[]
    order=[]
    for k in range(600):
        while len(deck)<8:
            for a,d in group[rng.permutation(len(group))]:
                deck.append(int(rng.choice(np.flatnonzero((data['array']==a)&(data['direction']==d)))))
        order.append(deck[:8])
        del deck[:8]
    previous=src.read(HERE.parent/'minimal/0-initial.json')
    assert previous['script_sha']==R.tb.sha256(Path(m.__file__)) and previous['weights_sha']==R.tb.sha256(HERE.parent/'minimal/0-initial.npz')
    def loss(p,f,geo,lab):
        az,di,el,_=R.forward_logits(nnx.merge(graph,p,rest),f,geo)
        return sum(w*optax.softmax_cross_entropy_with_integer_labels(l,lab[:,i]).mean()
                   for i,(l,w) in enumerate(((az,1.),(el,1.),(di,.5))))
    def arm(warmup,end):
        lr=optax.join_schedules([optax.linear_schedule(0.,1e-4,warmup),optax.constant_schedule(1e-4)],[warmup])
        tx=optax.adamw(lr,**R.CFG['adamw'])
        @jax.jit
        def step(p,state,f,g,lab):
            _,grad=jax.value_and_grad(loss)(p,f,g,lab)
            delta,state=tx.update(grad,state,p)
            return optax.apply_updates(p,delta),state
        p=init
        state=tx.init(p)
        hist=[]
        for k in range(end+1):
            if k in (0,50,200,400,600):
                hist.append(dict(step=k,train=evaluate(p,data),dev=evaluate(p,valid)))
            if k<end:
                idx=order[k]
                p,state=step(p,state,data['f'][idx],data['m'][idx],data['lab'][idx])
        return p,hist
    _,base=arm(200,50)
    assert base==previous['history'][:2]
    p,hist=arm(2000,600)
    checkpoint=HERE/'endpoint.npz'
    R.tree_save(checkpoint,p)
    # Extract the exact pre-ReLU first dense output using the pinned full forward body.
    import inspect
    source=inspect.getsource(R.forward_logits)
    assert source.count('x = model.dense_1(x[:, 0])')==1
    scope=dict(R.__dict__)
    exec(source.replace('x = model.dense_1(x[:, 0])','return model.dense_1(x[:, 0])',1),scope)
    @jax.jit
    def hidden(params,f,g):
        return scope['forward_logits'](nnx.merge(graph,params,rest),f,g)
    def active(params):
        h=np.concatenate([np.asarray(hidden(params,valid['f'][i:i+8],valid['m'][i:i+8])) for i in range(0,len(valid['f']),8)])
        return dict(active_any=int((h>0).any(0).sum()),mean_active=float((h>0).sum(1).mean()))
    ctrl=src.read(HERE.parent/'minimal/controls-0.json')
    result=dict(control_first_50_exact=True,schedule_sha256=hashlib.sha256(np.array(order,dtype='<i4').tobytes()).hexdigest(),
                training_steps=600,warmup=2000,panel=hist,release_forced=ctrl['release']['forced_acc'],
                observer=[ctrl['observer_hits'],ctrl['observer_n']],endpoint_sha256=R.tb.sha256(checkpoint),
                first_relu=dict(warm200=active(R.tree_load(HERE.parent/'minimal/0-initial.npz',init)),warm2000=active(p)))
    avg=valid['w'].mean(axis=2,keepdims=True)
    mono={**valid,'f':utils.get_mag_phase_features(np.tile(np.repeat(avg[:12],4,axis=2),(2,1,1)),hparams=hp)}
    result['mono']=evaluate(p,mono)
    assert result['mono']['full_hits']<=12
    passed=lambda r:r['acc']>=.9 and r['cell_min']>=.75
    result['diagnostic_stage_pass']=all(passed(hist[-1][k]) for k in ('train','dev')) and ctrl['release']['forced_acc']>=.9 and ctrl['observer_hits']/ctrl['observer_n']>=.95
    if result['diagnostic_stage_pass']:
        held=ds(dry)
        loader,cfg,_,_=R.import_official()
        large=loader.load_model(checkpoint_path=R.tb.CKPT,hparams=cfg.HParams())
        result['independent']=evaluate(p,held)
        c=m.controls(held,large,hp)
        result['independent_controls']=c
        result['advance']=passed(result['independent']) and c['release']['forced_acc']>=.9 and c['observer_hits']/c['observer_n']>=.95
    else:
        result['advance']=False
    m.save(HERE/'result.json',result)
if __name__=='__main__':
    main()
