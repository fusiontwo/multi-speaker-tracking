"""Test transfer of released transformer blocks into the unmodified SMALL architecture."""
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import minimal as m
from minimal import R, src, np, jax, jnp, nnx, optax

OUT = HERE/'transfer'
INTERVALS = (0,128,512,1200,2400)
BATCH = 8


def transplant(small, large, copy_blocks):
    old = {jax.tree_util.keystr(p):v for p,v in jax.tree_util.tree_flatten_with_path(large)[0]}
    leaves, definition = jax.tree_util.tree_flatten_with_path(small)
    result = []
    slices = []
    for path, value in leaves:
        key = jax.tree_util.keystr(path)
        block = "['transformer_block_list']" in key
        if block and not copy_blocks:
            result.append(value)
            continue
        parent = key.replace("['transformer_block_list'][1]", "['transformer_block_list'][4]")
        other = old[parent]
        if other.shape != value.shape:
            axes = [i for i,(a,b) in enumerate(zip(other.shape,value.shape,strict=True)) if a!=b]
            assert len(axes)==1 and 'attention' in key
            axis, = axes
            assert other.shape[axis]==4 and value.shape[axis]==2
            other = jnp.take(other,jnp.array([0,1]),axis=axis)
            slices.append(key)
        assert other.shape == value.shape
        result.append(other)
    if copy_blocks:
        assert len(slices)==14, slices
    return jax.tree_util.tree_unflatten(definition,result)


def main():
    assert jax.default_backend()=='cpu' and R.MIC_LAYOUT=='repeat'
    OUT.mkdir(exist_ok=True)
    hp, graph, seed, rest, utils = R.build(R.SMALL,seed=0)
    loader, config, _, _ = R.import_official()
    large = loader.load_model(checkpoint_path=R.tb.CKPT,hparams=config.HParams())
    large_params = nnx.state(large,nnx.Param)
    _, release_digest = R.tb.state_fingerprint(large)
    assert release_digest == src.read(HERE.parents[1]/'gemma/spatial-binding.json')['restored_encoder_state']
    initial = {name:transplant(seed,large_params,name=='blocks') for name in ('control','blocks')}
    assert R.params_digest(initial['control']) != R.params_digest(initial['blocks'])
    parent = src.read(HERE/'transition/roster.json')
    train,tr = m.speech([R.LIBRI/r[0] for r in parent['train']],32)
    dev,dv = m.speech([R.LIBRI/r[0] for r in parent['dev']],12)
    assert tr == parent['train'] and dv == parent['dev']
    exclude = {r[0].split('/')[1] for r in tr+dv}
    old_test = (HERE.parent/'warmup/reserved.json').read_text()
    files = [f for f in R.libri_files('test-clean') if f.parent.parent.name not in exclude and
             ('/'+f.parent.parent.name+'/') not in old_test]
    held,hr = m.speech(files,12)
    assert not {r[0].split('/')[1] for r in hr}&exclude
    design = dict(protocol=R.tb.sha256(HERE/'transfer.md'),code=R.tb.sha256(Path(__file__)),
        train=tr,dev=dv,test=hr,initial={k:R.params_digest(v) for k,v in initial.items()},release=release_digest)
    receipt = OUT/'binding.json'
    if receipt.exists(): assert src.read(receipt)==design
    else: m.save(receipt,design)
    tx=optax.adamw(optax.join_schedules([optax.linear_schedule(0.,1e-4,2000),optax.constant_schedule(1e-4)],[2000]),**R.CFG['adamw'])
    @jax.jit
    def update(p,state,x,g,lab):
        def objective(q):
            az,di,el,_=R.forward_logits(nnx.merge(graph,q,rest),x,g)
            return sum(w*optax.softmax_cross_entropy_with_integer_labels(h,lab[:,i]).mean()
                       for i,(h,w) in enumerate(((az,1.),(el,1.),(di,.5))))
        loss,grad=jax.value_and_grad(objective)(p)
        delta,state=tx.update(grad,state,p)
        return optax.apply_updates(p,delta),state,loss
    @jax.jit
    def forward(p,x,g):
        return R.forward_logits(nnx.merge(graph,p,rest),x,g)[0]
    def evaluate(p,d,roll=False):
        geo=np.roll(d['m'],2,axis=1) if roll else d['m']
        logits=np.concatenate([np.asarray(forward(p,d['f'][i:i+BATCH],geo[i:i+BATCH])) for i in range(0,len(geo),BATCH)])
        return m.score(logits,d)
    accepted=lambda r:r['acc']>=.90 and r['cell_min']>=.75
    render=src.renderer()
    stages=[([0],m.TWO),([0],m.EIGHT),([0,180],m.EIGHT),([0,90,180,270],m.EIGHT)]
    active=list(initial)
    last={}
    for si,(angles,bearings) in enumerate(stages):
        data={s:m.corpus(x,m.rings(angles),bearings,render,hp,utils) for s,x in [('train',train),('dev',dev)]}
        controls=OUT/f'stage-{si}-controls.json'
        if not controls.exists():m.save(controls,m.controls(data['dev'],large,hp))
        check=src.read(controls)
        positive=check['release']['forced_acc']>=.90 and check['observer_hits']>=.95*check['observer_n']
        d=data['train']
        seed_rng=np.random.default_rng(121417+si)
        cells=np.unique(np.stack([d['array'],d['direction']],axis=1),axis=0)
        indices=[]
        while len(indices)<2400*BATCH:
            for cell in seed_rng.permutation(cells):
                pool=np.flatnonzero((d['array']==cell[0])&(d['direction']==cell[1]))
                indices.append(seed_rng.choice(pool))
        indices=np.array(indices[:2400*BATCH],dtype='i4').reshape(2400,BATCH)
        eligible=[]
        for arm in active:
            base=OUT/f'{arm}-{si}'
            base.mkdir(exist_ok=True)
            final=base/'result.json'
            ck=base/'resume.npz'
            ledger=base/'committed.json'
            if final.is_file():
                result=src.read(final)
                assert result['checkpoint']==R.tb.sha256(ck)
                if result['passed']:eligible.append(arm)
                last[arm]=result
                continue
            p=initial[arm];state=tx.init(p)
            template=(p,state,jnp.int32(0),jnp.float32(0))
            step=0;spent=0.
            if ck.is_file():
                p,state,idx,elapsed=R.tree_load(ck,template);step=int(idx);spent=float(elapsed)
            elif si:
                p,state,_,_=R.tree_load(OUT/f'{arm}-{si-1}/resume.npz',template)
            start=time.monotonic()
            result=None
            for k in range(step,2401):
                if k in INTERVALS:
                    scored=base/f'eval-{k}.json'
                    if not scored.is_file():m.save(scored,{s:evaluate(p,q) for s,q in data.items()})
                    result=src.read(scored)
                if k==2400 or spent+time.monotonic()-start>=1200:break
                ix=indices[k]
                p,state,loss=update(p,state,d['f'][ix],d['m'][ix],d['lab'][ix])
                loss=float(loss)
                assert np.isfinite(loss)
                elapsed=spent+time.monotonic()-start
                R.tree_save(ck,(p,state,jnp.int32(k+1),jnp.float32(elapsed)))
                if (k+1)%50==0:m.save(ledger,dict(step=k+1,samples=(k+1)*BATCH,loss=loss,seconds=elapsed,
                    samples_hash=src.sha(indices),checkpoint=str(ck)))
            measured=dict(step=k,passed=False,checkpoint=R.tb.sha256(ck),trainable_parameters=sum(x.size for x in jax.tree.leaves(p)))
            if k==2400 and all(accepted(v) for v in result.values()) and positive:
                test=m.corpus(held,m.rings(angles),bearings,render,hp,utils)
                measured['test']=evaluate(p,test)
                measured['test_shifted_geometry']=evaluate(p,test,True)
                measured['passed']=accepted(measured['test'])
                if measured['passed']:eligible.append(arm)
                if measured['passed'] and si==len(stages)-1:
                    new=m.corpus(held,m.rings([45]),bearings,render,hp,utils)
                    measured['new_geometry']=evaluate(p,new)
                    measured['new_geometry_shifted']=evaluate(p,new,True)
            m.save(final,measured)
            last[arm]=measured
        active=eligible
        if not active: break
    m.save(OUT/'result.json',dict(terminal_stage=si,last=last,eligible=active,official_updates=0))


if __name__=='__main__':
    main()
