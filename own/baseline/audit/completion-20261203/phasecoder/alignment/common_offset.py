"""Controlled continuation from the same native-input endpoint with common-phase augmentation."""
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import minimal as m
from minimal import R,src,np,jax,jnp,nnx,optax


def augment(f,key):
    mag,phase=jnp.split(f,2,axis=-1)
    delta=jax.random.uniform(key,(len(f),1,phase.shape[2],1),minval=-jnp.pi,maxval=jnp.pi)
    angles=phase+delta
    phi=jnp.arctan2(jnp.sin(angles),jnp.cos(angles))
    return jnp.where((jnp.arange(len(f))%2==0)[:,None,None,None],jnp.concatenate([mag,phi],axis=-1),f)


def main():
    assert jax.default_backend()=='cpu' and R.MIC_LAYOUT=='repeat'
    parent_dir=HERE/'transition'
    parent=parent_dir/'abrupt/resume.npz'
    expected=src.read(parent_dir/'abrupt/result.json')['checkpoint_sha']
    assert R.tb.sha256(parent)==expected
    prior=src.read(parent_dir/'roster.json')
    used={r[0].split('/')[1] for key in ('dev','train','held') for r in prior[key]}
    train,tr=m.speech([R.LIBRI/r[0] for r in prior['train']],32)
    dev,dr=m.speech([R.LIBRI/r[0] for r in prior['dev']],12)
    held,hr=m.speech([R.LIBRI/r[0] for r in prior['held']],12)
    fresh,fr=m.speech([f for f in R.val_pool_files(600) if f.parent.parent.name not in used],16)
    assert (tr,dr,hr)==(prior['train'],prior['dev'],prior['held']) and not {r[0].split('/')[1] for r in fr}&used
    out=HERE/'common-offset'
    out.mkdir(exist_ok=True)
    hp,graph,initial,rest,utils=R.build(R.SMALL,seed=0)
    render=src.renderer()
    build=lambda x,yaw=0:m.corpus(x,m.rings([yaw]),m.TWO,render,hp,utils)
    data={k:build(x) for k,x in [('train',train),('dev',dev),('held',held),('fresh',fresh)]}
    raw=data['train']['f'][:8]
    z=np.asarray(augment(raw,jax.random.key(9)))
    np.testing.assert_array_equal(z[1::2],raw[1::2])
    np.testing.assert_array_equal(z[...,:4],raw[...,:4])
    for i in range(1,4):
        np.testing.assert_allclose(np.exp(1j*(z[...,4+i]-z[...,4])),np.exp(1j*(raw[...,4+i]-raw[...,4])),atol=2e-6)
    rng=np.random.default_rng(204063)
    direction=data['train']['direction']
    indices=np.stack([rng.permutation(np.concatenate([rng.choice(np.flatnonzero(direction==k),4,replace=False)
        for k in np.unique(direction)])) for _ in range(2400)]).astype('<i4')
    design=dict(protocol=R.tb.sha256(HERE/'common-offset.md'),code=R.tb.sha256(Path(__file__)),
        parent=expected,roster=R.tb.sha256(parent_dir/'roster.json'),fresh=fr,
        sample_indices=src.sha(indices),seed=204063)
    if (out/'design.json').exists(): assert src.read(out/'design.json')==design
    else:m.save(out/'design.json',design)
    control=out/'controls.json'
    if not control.exists():
        loader,hpc,_,_=R.import_official()
        large=loader.load_model(checkpoint_path=R.tb.CKPT,hparams=hpc.HParams())
        m.save(control,m.controls(data['fresh'],large,hp))
        del large
    checks=src.read(control)
    schedule=optax.join_schedules([optax.linear_schedule(0.,1e-4,2000),optax.constant_schedule(1e-4)],[2000])
    tx=optax.adamw(schedule,**R.CFG['adamw'])
    template=(initial,tx.init(initial),jnp.asarray(0,'i4'))
    @jax.jit
    def forward(p,f,g):
        return R.forward_logits(nnx.merge(graph,p,rest),f,g)[0]
    @jax.jit
    def update(p,state,f,g,lab,key,enabled):
        f=jax.lax.cond(enabled,lambda x:augment(x,key),lambda x:x,f)
        def objective(q):
            az,di,el,_=R.forward_logits(nnx.merge(graph,q,rest),f,g)
            return sum(w*optax.softmax_cross_entropy_with_integer_labels(h,lab[:,i]).mean()
                       for i,(h,w) in enumerate(((az,1.),(el,1.),(di,.5))))
        loss,grad=jax.value_and_grad(objective)(p)
        change,st=tx.update(grad,state,p)
        return optax.apply_updates(p,change),st,loss,grad['dense_azimuth']['bias'].value
    def evaluate(p,d,shift=False):
        g=np.roll(d['m'],2,axis=1) if shift else d['m']
        logits=np.concatenate([np.asarray(forward(p,d['f'][i:i+8],g[i:i+8])) for i in range(0,len(g),8)])
        prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
        return dict(**m.score(logits,d),correct_logit=float(logits[np.arange(len(g)),d['lab'][:,0]].mean()),
            class23_logit=float(logits[:,23].mean()),entropy=float(-np.sum(prob*np.log(np.maximum(prob,1e-30)),1).mean()))
    outcomes={}
    for name in ('native','random-offset'):
        folder=out/name
        folder.mkdir(exist_ok=True)
        snapshot=folder/'resume.npz'
        p,state,cursor=R.tree_load(snapshot if snapshot.exists() else parent,template)
        begin=int(cursor)
        birth=time.monotonic()
        for k in range(begin,3001):
            if k in (600,1000,2000,3000):
                point=folder/f'validation-{k}.json'
                if not point.exists():
                    scores={s:evaluate(p,d) for s,d in data.items()}
                    if k==600:
                        baseline=src.read(parent_dir/'abrupt/result.json')['raw']
                        assert all(scores[s]['counts']==b['counts'] for s,b in baseline.items())
                    moments={jax.tree_util.keystr(path):np.asarray(v).tolist() for path,v in jax.tree_util.tree_leaves_with_path(state)
                             if 'dense_azimuth' in jax.tree_util.keystr(path) and 'bias' in jax.tree_util.keystr(path)}
                    m.save(point,dict(scores=scores,geometry_shift=evaluate(p,data['fresh'],True),
                        bias=np.asarray(p['dense_azimuth']['bias'].value).tolist(),moments=moments))
            if k==3000:break
            ix=indices[k-600]
            p,state,loss,grad=update(p,state,data['train']['f'][ix],data['train']['m'][ix],data['train']['lab'][ix],
                jax.random.fold_in(jax.random.key(204063),k),name!='native')
            loss=float(loss)
            assert np.isfinite(loss)
            R.tree_save(snapshot,(p,state,jnp.asarray(k+1,'i4')))
            if (k+1)%50==0:
                m.save(folder/'progress.json',dict(step=k+1,next_sample=8*(k+1-600),loss=loss,azimuth_bias_gradient=np.asarray(grad).tolist(),
                    lr=float(schedule(k)),steps_min=60*(k+1-begin)/(time.monotonic()-birth),
                    completed_evals=[n for n in (600,1000,2000,3000) if (folder/f'validation-{n}.json').is_file()]))
        scores=src.read(folder/'validation-3000.json')['scores']
        passed=all(v['acc']>=.90 and v['cell_min']>=.75 for v in scores.values()) and checks['release']['forced_acc']>=.90 and checks['observer_hits']>=.95*checks['observer_n']
        result=dict(scores=scores,passed=passed,checkpoint_sha=R.tb.sha256(snapshot))
        if passed:
            d=build(fresh,180)
            result['new_yaw']=dict(native=evaluate(p,d),shifted=evaluate(p,d,True))
        outcomes[name]=result
        m.save(folder/'result.json',result)
    m.save(out/'result.json',dict(arms=outcomes,official_updates=0))
if __name__=='__main__':main()
