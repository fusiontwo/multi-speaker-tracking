"""Isolate common phase during adaptation to the published raw input."""
import hashlib
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import alignment
import minimal as m
from minimal import R,src,np,jax,jnp,nnx,optax

def features(f,a):
    mag,phi=jnp.split(f,2,axis=-1)
    shifted=phi-(1.-a)*phi[...,:1]
    wrapped=jnp.arctan2(jnp.sin(shifted),jnp.cos(shifted))
    return jnp.where(a==1,f,jnp.concatenate([mag,wrapped],axis=-1))

def main():
    assert jax.default_backend()=='cpu' and R.MIC_LAYOUT=='repeat'
    root=HERE.parent
    saved=HERE/'0-repeat-relative.npz'
    assert R.tb.sha256(saved)==src.read(HERE/'0-repeat-relative.json')['checkpoint_sha']
    seed=src.read(root/'minimal/contexts.json')
    old={r[0].split('/')[1] for r in seed['train']}
    train,tr=m.speech([p for p in R.train_pool_files(9,900) if p.parent.parent.name not in old],32)
    dev,ds=m.speech(R.val_pool_files(600),12)
    held_meta=src.read(HERE/'independent-contexts.json')
    held,hs=m.speech([R.LIBRI/r[0] for r in held_meta],12)
    assert seed['dev']==ds and hs==held_meta
    pools=[{r[0].split('/')[1] for r in rows} for rows in (tr,ds,hs)]
    assert all(a.isdisjoint(b) for i,a in enumerate(pools) for b in pools[i+1:])
    hp,graph,initial,rest,util=R.build(R.SMALL,seed=0)
    start=R.tree_load(saved,initial)
    render=src.renderer()
    def build(dry,yaw=0):return m.corpus(dry,m.rings([yaw]),m.TWO,render,hp,util)
    data={k:build(v) for k,v in [('train',train),('dev',dev),('held',held)]}
    f=data['held']['f'][:2]
    np.testing.assert_array_equal(features(f,1.),f)
    np.testing.assert_array_equal(features(f,0.),alignment.feature(f,True))
    z=np.asarray(features(f,.51))
    np.testing.assert_array_equal(z[...,:4],f[...,:4])
    for i in range(1,4):
        np.testing.assert_allclose(np.exp(1j*(z[...,4+i]-z[...,4])),np.exp(1j*(f[...,4+i]-f[...,4])),atol=2e-6)
    rng=np.random.default_rng(319240)
    directions=data['train']['direction']
    indices=np.stack([rng.permutation(np.concatenate([rng.choice(np.flatnonzero(directions==k),4,replace=False)
                                   for k in np.unique(directions)])) for _ in range(600)]).astype('<i4')
    design=R.tb.sha256(HERE/'transition-registration.md')
    roster=dict(train=tr,dev=ds,held=hs,order_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),seed=319240,design=design)
    dest=HERE/'transition'
    dest.mkdir(exist_ok=True)
    rosterfile=dest/'roster.json'
    if rosterfile.exists():assert src.read(rosterfile)==roster
    else:m.save(rosterfile,roster)
    loader,hpc,_,_=R.import_official()
    release=loader.load_model(checkpoint_path=R.tb.CKPT,hparams=hpc.HParams())
    checks=m.controls(data['held'],release,hp)
    del release
    m.save(dest/'controls.json',checks)
    schedule=optax.join_schedules([optax.linear_schedule(0.,1e-4,2000),optax.constant_schedule(1e-4)],[2000])
    tx=optax.adamw(schedule,**R.CFG['adamw'])
    def heads(p,f,g,a):return R.forward_logits(nnx.merge(graph,p,rest),features(f,a),g)
    @jax.jit
    def update(p,state,f,g,lab,a):
        def loss(q):
            az,di,el,_=heads(q,f,g,a)
            return sum(w*optax.softmax_cross_entropy_with_integer_labels(h,lab[:,i]).mean() for i,(h,w) in enumerate(((az,1.),(el,1.),(di,.5))))
        val,grad=jax.value_and_grad(loss)(p)
        u,state=tx.update(grad,state,p)
        return optax.apply_updates(p,u),state,val
    infer=jax.jit(lambda p,f,g,a:heads(p,f,g,a)[0])
    def score(p,d,alpha=1.,geometry=None):
        g=d['m'] if geometry is None else geometry
        z=np.concatenate([np.asarray(infer(p,d['f'][i:i+8],g[i:i+8],alpha)) for i in range(0,len(g),8)])
        return dict(m.score(z,d),predicted=z.argmax(1).tolist())
    outcomes={}
    for mode in ('abrupt','gradual'):
        work=dest/mode
        work.mkdir(exist_ok=True)
        binding=dict(code=R.tb.sha256(Path(__file__)),design=design,parent=R.tb.sha256(saved),roster=R.tb.sha256(rosterfile),
                     mode=mode,architecture=R.SMALL,backend='cpu-fp32',amp=False,schedule=R.CFG['adamw'],effective_batch=8)
        bound=work/'binding.json'
        if bound.exists(): assert src.read(bound)==binding
        else:m.save(bound,binding)
        snapshot=work/'resume.npz'
        template=(start,tx.init(start),jnp.asarray(0,'i4'))
        p,st,cursor=R.tree_load(snapshot,template) if snapshot.exists() else template
        begin=int(cursor)
        birth=time.monotonic()
        for k in range(begin,601):
            if k in (0,200,400,600):
                point=work/f'native-{k}.json'
                if point.exists():assert src.read(point)['binding']==binding
                else:m.save(point,dict(binding=binding,metrics={s:score(p,d) for s,d in data.items()}))
            if k==600:break
            ratio=1. if mode=='abrupt' else min(1.,k/399.)
            ix=indices[k];d=data['train']
            p,st,loss=update(p,st,d['f'][ix],d['m'][ix],d['lab'][ix],ratio)
            assert np.isfinite(np.asarray(loss))
            if (k+1)%10==0:
                R.tree_save(snapshot,(p,st,jnp.asarray(k+1,'i4')))
                m.save(work/'progress.json',dict(optimizer_step=k+1,next_sample=8*(k+1),loss=float(loss),
                       steps_min=60*(k+1-begin)/(time.monotonic()-birth),completed_evals=[i for i in (0,200,400,600) if (work/f'native-{i}.json').is_file()]))
        endpoint=src.read(work/'native-600.json')['metrics']
        good=all(v['acc']>=.90 and v['cell_min']>=.75 for v in endpoint.values()) and checks['release']['forced_acc']>=.90 and checks['observer_hits']>=.95*checks['observer_n']
        result=dict(binding=binding,raw=endpoint,relative=score(p,data['held'],0.),passed_raw=good,
                    checkpoint_sha=R.tb.sha256(snapshot),official_paper_updates=0)
        if good:
            d=build(held,180)
            result['new_yaw']=dict(raw=score(p,d),shuffled=score(p,d,geometry=np.roll(d['m'],1,axis=1)))
        m.save(work/'result.json',result)
        outcomes[mode]=result
    m.save(dest/'result.json',outcomes)
if __name__=='__main__':main()
