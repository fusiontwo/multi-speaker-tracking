"""Sequential independent learnability checks on crossed direction and geometry."""
import hashlib
import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import soundfile as sf
from flax import nnx

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"phasecoder-geometry-followup"))
import continuous_axes as src
R=src.R
TWO=(-90,90)
EIGHT=(-180,-130,-90,-40,0,50,90,140)
BATCH=8
STEPS=600


def save(path,v):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,indent=1,allow_nan=False)+"\n")
    tmp.replace(path)


def speech(files,n):
    rows=[]
    dry=[]
    seen=set()
    for p in files:
        spk=p.parent.parent.name
        if spk in seen:
            continue
        x,sr=sf.read(p,dtype="float32")
        assert sr==R.FS
        if len(x)<R.FRAME:
            continue
        ix=np.arange(0,len(x)-R.FRAME+1,R.FRAME//2)
        cs=np.r_[0.,np.cumsum(x.astype("f8")**2)]
        o=int(ix[np.argmax(cs[ix+R.FRAME]-cs[ix])])
        frame=np.zeros(R.CTX,np.float32)
        context=x[max(0,o-R.LH+1):o+R.FRAME]
        frame[-len(context):]=context
        dry.append(frame)
        rows.append([str(p.relative_to(R.LIBRI)),o,hashlib.sha256(frame).hexdigest()])
        seen.add(spk)
        if len(dry)==n:
            break
    assert len(dry)==n
    return np.stack(dry), rows


def rings(angles):
    phi=np.deg2rad(np.asarray(angles)[:,None]+90*np.arange(4))
    return .045*np.stack([np.cos(phi),np.sin(phi),np.zeros_like(phi)],axis=2)


def corpus(dry,arrays,angles,render,hp,utils):
    world=np.deg2rad(angles)
    points=2*np.stack([np.cos(world),np.sin(world),np.zeros_like(world)],1)
    ia,it,ix=np.indices((len(arrays),len(points),len(dry))).reshape(3,-1)
    m=arrays[ia]
    assert np.max(src.angle_error(np.rad2deg(np.arctan2(points[it,1],points[it,0])),np.asarray(angles)[it]))<1e-7
    dist=np.linalg.norm(points[it,None]-m,axis=2).astype("f4")
    waves=np.concatenate([np.array(render(dry[ix[k:k+BATCH]],dist[k:k+BATCH])) for k in range(0,len(ix),BATCH)])
    coords=R.mpe_batch(m).astype("f4")
    feats=[np.array(utils.get_mag_phase_features(waves[k:k+BATCH],hparams=hp)) for k in range(0,len(ix),BATCH)]
    truth=np.asarray(angles)[it]
    target=np.abs(R.grids()[0][None]-truth[:,None]).argmin(axis=1)
    labels=np.stack((target,np.full(len(ix),8),np.full(len(ix),int(np.abs(R.grids()[2]-2).argmin()))),1)
    return dict(f=np.concatenate(feats),m=coords,lab=labels.astype("i4"),truth=truth,
                array=ia,direction=it,context=ix,w=waves,xyz=m,source=points[it])


def score(logits,data):
    az=data["truth"]
    pred=logits.argmax(1)
    forced=logits[:,:37].argmax(1)
    err=src.angle_error(10*forced-180,az)
    hit=(pred!=37)&(err<=10)
    cell=[float(hit[(data["array"]==g)&(data["direction"]==d)].mean())
          for g in np.unique(data["array"]) for d in np.unique(data["direction"])]
    return dict(n=len(hit),full_hits=int(hit.sum()),acc=float(hit.mean()),forced_acc=float((err<=10).mean()),
                mae=float(err.mean()),cell_min=min(cell),cell_acc=cell,counts=np.bincount(pred,minlength=38).tolist())


def controls(data,large,h):
    n=len(data["truth"])
    logits=np.concatenate([np.array(R.forward_logits(large,jnp.asarray(data["f"][i:i+BATCH]),
                  jnp.asarray(data["m"][i:i+BATCH]))[0]) for i in range(0,n,BATCH)])
    # A deterministic subset includes both the first and last dev speaker per physical cell.
    chosen=(data["context"]==0)|(data["context"]==data["context"].max())
    obs=[src.observe(*args)[0] for args in zip(*(data[k][chosen] for k in ("w","xyz","source","truth")))]
    truth=data["truth"][chosen]
    return dict(release=score(logits,data),observer_hits=int(np.sum(src.angle_error(np.array(obs),truth)<=10)),observer_n=len(obs))


def main():
    assert jax.default_backend()=="cpu"
    render=src.renderer()
    hp,gd,initial,rest,ut=R.build(R.SMALL,seed=0)
    ckpt=src.PARENT/"final-params.npz"
    assert R.tb.sha256(ckpt)==src.read(src.PARENT/"verified.json")["checkpoint_sha256"]
    end=R.tree_load(ckpt,initial)
    train,trmeta=speech(R.train_pool_files(9,900),16)
    dev,demeta=speech(R.val_pool_files(600),12)
    assert not {r[0].split("/")[1] for r in trmeta}&{r[0].split("/")[1] for r in demeta}
    loader,config,_,_=R.import_official()
    large=loader.load_model(checkpoint_path=R.tb.CKPT,hparams=config.HParams())
    sched=optax.join_schedules([optax.linear_schedule(0.,1e-4,200),optax.constant_schedule(1e-4)],[200])
    tx=optax.adamw(sched,**R.CFG["adamw"])
    def loss(p,f,m,lab):
        az,di,el,_=R.forward_logits(nnx.merge(gd,p,rest),f,m)
        return sum(w*optax.softmax_cross_entropy_with_integer_labels(l,lab[:,i]).mean()
                   for i,(l,w) in enumerate(((az,1.),(el,1.),(di,.5))))
    @jax.jit
    def update(p,state,f,m,lab):
        l,g=jax.value_and_grad(loss)(p,f,m,lab)
        delta,state=tx.update(g,state,p)
        return optax.apply_updates(p,delta),state,l
    @jax.jit
    def infer(p,f,m):
        return R.forward_logits(nnx.merge(gd,p,rest),f,m)[0]
    def evaluate(p,ds,mode="normal"):
        m=ds["m"]
        if mode=="zero":
            m=np.zeros_like(m)
        if mode=="shuffled":
            m=np.roll(m,1,axis=1)
        logit=np.concatenate([np.array(infer(p,ds["f"][k:k+BATCH],m[k:k+BATCH])) for k in range(0,len(m),BATCH)])
        return score(logit,ds)
    dest=HERE/"minimal"
    dest.mkdir(exist_ok=True)
    save(dest/"contexts.json",dict(train=trmeta,dev=demeta))
    for idx,(yaw,bearings) in enumerate([([0],TWO),([0],EIGHT),([0,180],TWO),([0,180],EIGHT),([0,180,90,270],EIGHT)]):
        tt=corpus(train,rings(yaw),bearings,render,hp,ut)
        vv=corpus(dev,rings(yaw),bearings,render,hp,ut)
        ctrl=controls(vv,large,hp)
        save(dest/f"controls-{idx}.json",ctrl)
        arms=[("initial",initial),("endpoint",end)] if idx==0 else [("initial",initial)]
        advance=False
        for name,start in arms:
            ck=dest/f"{idx}-{name}.npz"
            receipt=dest/f"{idx}-{name}.json"
            if receipt.exists():
                prev=src.read(receipt)
                assert prev["weights_sha"]==R.tb.sha256(ck) and prev["script_sha"]==R.tb.sha256(Path(__file__))
                if name=="initial":
                    advance=prev["passed"]
                continue
            p=start
            st=tx.init(p)
            rng=np.random.default_rng(908)
            hist=[]
            group=np.unique(np.stack([tt["array"],tt["direction"]],axis=1),axis=0)
            deck=[]
            for step in range(STEPS+1):
                if step in (0,50,200,400,STEPS):
                    hist.append(dict(step=step,train=evaluate(p,tt),dev=evaluate(p,vv)))
                    save(dest/f"{idx}-{name}-curve.json",hist)
                if step==STEPS:
                    break
                while len(deck)<BATCH:
                    for a,d in group[rng.permutation(len(group))]:
                        deck.append(int(rng.choice(np.flatnonzero((tt["array"]==a)&(tt["direction"]==d)))))
                ix=deck[:BATCH]
                del deck[:BATCH]
                p,st,l=update(p,st,tt["f"][ix],tt["m"][ix],tt["lab"][ix])
            passed=all(hist[-1][s]["acc"]>=.90 and hist[-1][s]["cell_min"]>=.75 for s in ("train","dev"))
            passed=passed and ctrl["release"]["forced_acc"]>=.90 and ctrl["observer_hits"]/ctrl["observer_n"]>=.95
            if name=="initial":
                advance=passed
            R.tree_save(ck,p)
            rec=dict(passed=passed,history=hist,control=ctrl,weights_sha=R.tb.sha256(ck),
                     script_sha=R.tb.sha256(Path(__file__)),registration_sha=R.tb.sha256(HERE/"minimal-registration.md"))
            if len(yaw)>1:
                rec["zero"]=evaluate(p,vv,"zero")
                rec["shuffled"]=evaluate(p,vv,"shuffled")
            save(receipt,rec)
        if not advance:
            return
    p=R.tree_load(dest/"4-initial.npz",initial)
    novel=src.gate._gate3d_microphones(np.random.default_rng(829461),4,4)
    for name,arrays in [("novel_yaws",rings([35,120,210,320])),("arbitrary",novel)]:
        vv=corpus(dev,arrays,EIGHT,render,hp,ut)
        save(dest/f"{name}.json",dict(controls=controls(vv,large,hp),normal=evaluate(p,vv),zero=evaluate(p,vv,"zero"),
                                       shuffled=evaluate(p,vv,"shuffled")))


if __name__=="__main__":
    main()
