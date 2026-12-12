"""Matched training intervention at the feature and microphone-position inputs."""
import argparse
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import minimal as m
from minimal import R,src,np,jax,jnp,nnx,optax


def feature(x,relative):
    if not relative:
        return x
    mag,phase=jnp.split(x,2,axis=-1)
    d=phase-phase[...,:1]
    return jnp.concatenate([mag,jnp.arctan2(jnp.sin(d),jnp.cos(d))],axis=-1)


def regress():
    mic=np.arange(4)[None,:,None]
    frame=np.arange(33*4).reshape(33,4)
    np.testing.assert_array_equal(np.tile(mic,(1,33,1)).ravel(),(frame%4).ravel())
    assert np.count_nonzero(np.repeat(mic,33,axis=1).ravel()!=(frame%4).ravel())==96
    phi=np.array([.1,1.,-2.,2.5],dtype=np.float32)
    x=np.r_[np.zeros(4),phi].astype("f4")
    y=np.r_[np.zeros(4),np.angle(np.exp(1j*(phi+2)))].astype("f4")
    np.testing.assert_allclose(feature(x,True),feature(y,True),atol=5e-7)
    assert not np.allclose(x,y)


def main(stage, diagnostic=False):
    regress()
    out=HERE/("relative-series" if diagnostic else "alignment")
    R.MIC_LAYOUT="repeat"  # Published positive control always uses its native layout.
    out.mkdir(exist_ok=True)
    ds=src.read(HERE/"minimal/contexts.json")
    names={r[0].split("/")[1] for r in ds["dev"]+src.read(HERE/"diversity/fresh-contexts.json")}
    fresh,labels=m.speech([p for p in R.val_pool_files(600) if p.parent.parent.name not in names],12)
    m.save(out/"independent-contexts.json",labels)
    train,_=m.speech(R.train_pool_files(9,900),16)
    dev,_=m.speech(R.val_pool_files(600),12)
    settings=[([0],m.TWO),([0],m.EIGHT),([0,180],m.TWO),([0,180],m.EIGHT),([0,180,90,270],m.EIGHT)]
    yaw,bearings=settings[stage]
    hp,gd,start,rest,ut=R.build(R.SMALL,seed=0)
    renderer=src.renderer()
    def corpus(dry):return m.corpus(dry,m.rings(yaw),bearings,renderer,hp,ut)
    tt,vv,hh=map(corpus,(train,dev,fresh))
    loader,cfg,_,_=R.import_official()
    large=loader.load_model(checkpoint_path=R.tb.CKPT,hparams=cfg.HParams())
    ctrl=m.controls(hh,large,hp)
    m.save(out/f"controls-{stage}.json",ctrl)
    del large
    variants = ([("repeat",False),("tile",False),("repeat",True),("tile",True)] if stage==0 else [("tile",False)])
    if diagnostic:
        variants = [("tile", True)]
    for layout,relative in variants:
        R.MIC_LAYOUT=layout
        name=f"{stage}-{layout}-{'relative' if relative else 'raw'}"
        sched=optax.join_schedules([optax.linear_schedule(0.,1e-4,200),optax.constant_schedule(1e-4)],[200])
        tx=optax.adamw(sched,**R.CFG["adamw"])
        def heads(p,f,pos):
            return R.forward_logits(nnx.merge(gd,p,rest),feature(f,relative),pos)
        def loss(p,f,pos,lab):
            az,di,el,_=heads(p,f,pos)
            return sum(w*optax.softmax_cross_entropy_with_integer_labels(l,lab[:,i]).mean()
                       for i,(l,w) in enumerate(((az,1.),(el,1.),(di,.5))))
        @jax.jit
        def step(p,st,f,pos,lab):
            val,gr=jax.value_and_grad(loss)(p,f,pos,lab)
            u,st=tx.update(gr,st,p)
            return optax.apply_updates(p,u),st,val
        @jax.jit
        def pred(p,f,pos):return heads(p,f,pos)[0]
        def evaluate(p,s,pos=None,f=None):
            pos=s["m"] if pos is None else pos
            f=s["f"] if f is None else f
            z=np.concatenate([np.array(pred(p,f[i:i+8],pos[i:i+8])) for i in range(0,len(f),8)])
            return m.score(z,s)
        if stage==0 and layout=="repeat" and not relative:
            saved=HERE/"minimal/0-initial.npz"
            assert R.tb.sha256(saved)==src.read(HERE/"minimal/0-initial.json")["weights_sha"]
            p=R.tree_load(saved,start)
        else:
            p=start
            st=tx.init(p)
            rng=np.random.default_rng(908)
            group=np.unique(np.stack([tt["array"],tt["direction"]],axis=1),axis=0)
            deck=[]
            for _ in range(m.STEPS):
                while len(deck)<8:
                    for a,d in group[rng.permutation(len(group))]:
                        deck.append(rng.choice(np.flatnonzero((tt["array"]==a)&(tt["direction"]==d))))
                ix=deck[:8]
                del deck[:8]
                p,st,l=step(p,st,tt["f"][ix],tt["m"][ix],tt["lab"][ix])
            saved=out/(name+".npz")
            R.tree_save(saved,p)
        result=dict(train=evaluate(p,tt),previous=evaluate(p,vv),independent=evaluate(p,hh),
                    zero_geometry=evaluate(p,hh,np.zeros_like(hh["m"])),
                    shuffled=evaluate(p,hh,np.roll(hh["m"],1,axis=1)),checkpoint_sha=R.tb.sha256(saved))
        if diagnostic:
            # Rebuild the features after permuting raw channels, including the new phase reference.
            perm = np.roll(np.arange(hh["w"].shape[-1]), 1)
            perm_waves = hh["w"][:, :, perm]
            perm_features = np.concatenate([np.array(ut.get_mag_phase_features(perm_waves[i:i+8],hparams=hp))
                                           for i in range(0,len(perm_waves),8)])
            perm_coords = hh["m"][:, perm, :]
            result["audio_only_permutation"] = evaluate(p,hh,f=perm_features)
            result["joint_permutation"] = evaluate(p,hh,pos=perm_coords,f=perm_features)
        if stage==0:
            mono=np.tile(np.repeat(hh["w"][:12].mean(axis=2,keepdims=True),4,axis=2),(2,1,1))
            result["mono"]=evaluate(p,hh,f=ut.get_mag_phase_features(mono,hparams=hp))
            assert result["mono"]["full_hits"]<=12
        result["passed"]=all(result[k]["acc"]>=.9 and result[k]["cell_min"]>=.75 for k in ("train","previous","independent")) and ctrl["observer_hits"]/ctrl["observer_n"]>=.95 and ctrl["release"]["forced_acc"]>=.90
        m.save(out/(name+".json"),result)
    endpoint = "relative" if diagnostic else "raw"
    return src.read(out/f"{stage}-tile-{endpoint}.json")["passed"]


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--relative-series", action="store_true")
    diagnostic = parser.parse_args().relative_series
    if diagnostic:
        assert src.read(HERE/"alignment/0-tile-relative.json")["passed"]
    for stage in range(1 if diagnostic else 0,5):
        if not main(stage,diagnostic):
            break
