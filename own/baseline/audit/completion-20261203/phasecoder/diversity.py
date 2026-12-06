"""Vary source excerpts while replaying the exact speaker and update schedule."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import minimal as m
from minimal import R,src,np,jax,jnp,nnx,optax,sf


def main():
    out=HERE/"diversity"
    out.mkdir(exist_ok=True)
    manifest=src.read(HERE/"minimal/contexts.json")
    speakers={r[0].split("/")[1] for r in manifest["dev"]}
    files=[p for p in R.val_pool_files(600) if p.parent.parent.name not in speakers]
    fresh,meta=m.speech(files,12)
    assert speakers.isdisjoint({r[0].split("/")[1] for r in meta})
    m.save(out/"fresh-contexts.json",meta)
    train,trmeta=m.speech(R.train_pool_files(9,900),16)
    assert trmeta==manifest["train"]
    dev,old=m.speech(R.val_pool_files(600),12)
    assert old==manifest["dev"]
    bank=[]
    for path,_,_ in trmeta:
        x,sr=sf.read(R.LIBRI/path,dtype="float32")
        starts=np.arange(0,len(x)-R.FRAME+1,R.FRAME)
        power=np.array([np.mean(x[i:i+R.FRAME]**2) for i in starts])
        bank.append((x,starts[power>=power.max()/16]))
    render=src.renderer()
    hp,gd,p,rest,ut=R.build(R.SMALL,seed=0)
    sched=optax.join_schedules([optax.linear_schedule(0.,1e-4,200),optax.constant_schedule(1e-4)],[200])
    tx=optax.adamw(sched,**R.CFG["adamw"])
    st=tx.init(p)
    geom=m.rings([0])
    ds=m.corpus(train,geom,m.TWO,render,hp,ut)
    log=[]
    rng=np.random.default_rng(908)
    rp=np.random.default_rng(564321)
    def loss(p,f,pos,labels):
        az,di,el,_=R.forward_logits(nnx.merge(gd,p,rest),f,pos)
        return sum(w*optax.softmax_cross_entropy_with_integer_labels(l,labels[:,i]).mean()
                   for i,(l,w) in enumerate(((az,1.),(el,1.),(di,.5))))
    @jax.jit
    def step(p,state,ctx,dist,pos,lab):
        feats=ut.get_mag_phase_features(render(ctx,dist),hparams=hp)
        l,gr=jax.value_and_grad(loss)(p,feats,pos,lab)
        delta,state=tx.update(gr,state,p)
        return optax.apply_updates(p,delta),state,l
    def evaluate(p,ds,mono=False):
        @jax.jit
        def predict(f,g):
            return R.forward_logits(nnx.merge(gd,p,rest),f,g)[0]
        z=[]
        f=ds["f"]
        if mono:
            # Exact equality is required within each paired two-direction context.
            summed=ds["w"].mean(axis=2,keepdims=True)
            n=len(summed)//2
            np.testing.assert_allclose(summed[:n],summed[n:],atol=1e-8,rtol=1e-5)
            w=np.tile(np.repeat(summed[:n],4,axis=2),(2,1,1))
            f=ut.get_mag_phase_features(w,hparams=hp)
        for i in range(0,len(f),8):
            z.append(np.asarray(predict(f[i:i+8],ds["m"][i:i+8])))
        return m.score(np.concatenate(z),ds)
    for k in range(m.STEPS):
        ix=[]
        for _ in range(4):
            for d in rng.permutation(2):
                ix.append(rng.choice(np.flatnonzero(ds["direction"]==d)))
        ctx=[]
        for i in ix:
            x,allowed=bank[ds["context"][i]]
            offset=int(rp.choice(allowed))
            clip=x[max(0,offset-R.LH+1):offset+R.FRAME]
            buf=np.zeros(R.CTX,"f4")
            buf[-len(clip):]=clip
            ctx.append(buf)
        dist=np.linalg.norm(ds["source"][ix,None]-ds["xyz"][ix],axis=2).astype("f4")
        p,st,l=step(p,st,np.stack(ctx),dist,ds["m"][ix],ds["lab"][ix])
        if (k+1)%100==0:
            log.append([k+1,float(l)])
            m.save(out/"loss.json",log)
    ck=out/"endpoint.npz"
    R.tree_save(ck,p)
    original_ck=HERE/"minimal/0-initial.npz"
    assert R.tb.sha256(original_ck)==src.read(HERE/"minimal/0-initial.json")["weights_sha"]
    initial=R.tree_load(original_ck,p)
    learner,config,_,_=R.import_official()
    large=learner.load_model(checkpoint_path=R.tb.CKPT,hparams=config.HParams())
    results={"weights":R.tb.sha256(ck),"original_weights":R.tb.sha256(original_ck),
             "n_active_contexts_by_speaker":[len(starts) for _,starts in bank],
             "train":evaluate(p,ds)}
    for name,dry in [("previous",dev),("fresh",fresh)]:
        panel=m.corpus(dry,geom,m.TWO,render,hp,ut)
        results[name]=dict(control=m.controls(panel,large,hp),old=evaluate(initial,panel),new=evaluate(p,panel),
                           mono_new=evaluate(p,panel,True))
        assert results[name]["mono_new"]["full_hits"]<=len(panel["w"])//2
    m.save(out/"scores.json",results)


if __name__=="__main__":
    main()
