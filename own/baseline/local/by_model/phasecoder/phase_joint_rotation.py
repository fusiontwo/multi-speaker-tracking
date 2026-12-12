"""Continue the progressive Small using paired physical rotations of varied clean scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import multiprocessing
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_continue import R, RUN, OUT as PARENT, END, SegmentSpeech, digest, early_wave, resources
from phase_pipeline_stream import room
from phase_pipeline_train import PLAN, independent_rooms
from phase_pipeline_subset import make_bank
from phase_factorial import measure
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np

OUT = RUN / "paired-rotation"
GROUPS = 8
UPDATES = 1024


def prepare():
    resources("cpu", start=True)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        for k in range(GROUPS):
            path = OUT / f"rooms-{k}.npz"
            proof = path.with_suffix(".json")
            if proof.is_file():
                assert digest(path) == json.loads(proof.read_text())["sha256"]
                continue
            resources("cpu")
            entries = list(pool.map(room,range(710000+k*32,710032+k*32)))
            R.write_shard(path,entries)
            R.write_json(proof,dict(sha256=digest(path),rooms=[
                dict(room=i, rt60=s["rt60"], measured=s["measured_rt60"]) for i,s in entries]))


def pairs(rng, speech, bank, render, step):
    """Each draw has two utterances per transfer function, followed by a rigid yaw and a wiring permutation."""
    c = int(rng.integers(3,9))
    full = rng.random() < .5
    dry, crops = speech.draw(rng,R.LH-1 if full else 1536)
    if full:
        shard = bank.shards[0]
        selected = rng.choice(np.flatnonzero(3+shard["room"]%6==c),8).repeat(2)
        b = R.assemble(rng,c,16,bank,list(dry),None,aligned_contexts=True,fixed_layout=True,
                       label_rir_support=True,entry_ids=selected,source_metadata=True)
        wave = render({k:b[k] for k in ("spc","rir","keep_s")})
        xyz, labels, truth = b["mics"], b["lab"], b["truth"]
        offset = b["source_xyz"]
        ids = 2*shard["room"][selected]+selected%2
    else:
        dims = rng.uniform([4,4,2.8],[9,9,4])
        center = dims/2
        xyz = rng.normal(size=(8,c,3))
        xyz -= xyz.mean(1,keepdims=True)
        xyz *= rng.uniform(.035,.09,(8,1,1))/np.linalg.norm(xyz,axis=2).max(1)[:,None,None]
        xyz = xyz.repeat(2,axis=0).astype("f4")
        offset = rng.uniform(.2,dims-.2,(8,3))-center
        offset[np.linalg.norm(offset,axis=1)<.1,0] += .2
        offset = offset.repeat(2,axis=0)
        wall = rng.uniform(.15,.8,6) if rng.random()<.75 else np.zeros(6)
        wave = early_wave(dry,xyz+center.astype("f4"),(offset+center).astype("f4"),dims.astype("f4"),wall.astype("f4"))
        labels, truth = R.source_targets(offset)
        drop = rng.random(16)<R.P_SPEECH_DROP
        wave = wave*jnp.asarray(~drop)[:,None,None]
        labels[drop] = (37,17,12)
        ids = -(step*8+np.arange(1,9)).repeat(2)
    angle = rng.uniform(-180,180,16)
    cosine,sine=np.cos(np.radians(angle)),np.sin(np.radians(angle))
    rotated=xyz.copy()
    rotated[:,:,0]=cosine[:,None]*xyz[:,:,0]-sine[:,None]*xyz[:,:,1]
    rotated[:,:,1]=sine[:,None]*xyz[:,:,0]+cosine[:,None]*xyz[:,:,1]
    perm = rng.permutation(c)
    y = labels.copy()
    on = y[:,0]!=37
    az = (truth[on,0]+angle[on]+180)%360-180
    y[on,0] = abs(az[:,None]-R.grids()[0]).argmin(1)
    if step % 256 == 0:
        transformed = offset.copy()
        transformed[:,0] = cosine*offset[:,0]-sine*offset[:,1]
        transformed[:,1] = sine*offset[:,0]+cosine*offset[:,1]
        expected, _ = R.source_targets(transformed)
        np.testing.assert_array_equal(y[on], expected[on])
        np.testing.assert_allclose(np.linalg.norm(xyz-offset[:,None],axis=2)[:,perm],
                                   np.linalg.norm(rotated[:,perm]-transformed[:,None],axis=2),atol=1e-6)
    return (jnp.concatenate((wave,wave[:,:,perm])),np.concatenate((xyz,rotated[:,perm])),
            np.concatenate((labels,y)),crops,ids,angle,perm)


def train(until):
    resources("gpu",start=True)
    assert jax.default_backend()=="gpu"
    jax.config.update("jax_default_matmul_precision","highest")
    hp,g,w,r,u=ctx=public()
    pred,grad,apply,tx=functions(ctx,"reference")
    state=(w,tx.init(w),np.int32(0),np.float32(0))
    path=OUT/"resume.npz"
    parent=PARENT/"resume.npz"
    w,mom,n,t=R.tree_load(path if path.exists() else parent,state)
    step=int(n)
    if not END<=step<=until<=END+GROUPS*UPDATES or not path.exists() and step!=END:
        raise ValueError("Unexpected training interval")
    elapsed=float(t) if path.exists() else 0.
    render=R.make_fns(g,r,hp,u)["wave"]
    feat=jax.jit(lambda wave:u.get_mag_phase_features(wave,hparams=hp))
    avg=jax.jit(lambda a,b:jax.tree.map(lambda x,y:(x+y)*.5,a,b))
    empty=jnp.zeros((16,1))
    evals,_=make_bank()
    evals.update(independent_rooms(render))
    panels={k:(np.concatenate([np.asarray(feat(q)) for q in np.split(wave,4)]),R.mpe_batch(c).astype("f4"),y,t)
            for k,(wave,c,y,t) in evals.items()}
    del evals
    exclude=set(json.loads((PARENT/"config.json").read_text())["files"])
    exclude.update(v["utterance"] for rows in json.loads((RUN.parent/"phase-pipeline-20261211/subset-manifest.json").read_text()).values() for v in rows)
    files=[p for p in R.libri_files("train-clean-100") if p.stem not in exclude]
    ordered=[files[i] for i in np.random.default_rng(3951).permutation(len(files))[:4096]]
    config=dict(parent=digest(parent), code_sha256=digest(Path(__file__)), training_files=[p.stem for p in ordered],
                first_update=END, effective_batch=32, micro=16, accumulation=2, cells_per_scene=2,
                objective="three native CE heads", clean_schedule=PLAN, room_groups=GROUPS, seed=730120)
    conf=OUT/"config.json"
    if conf.exists() and json.loads(conf.read_text())!=config:
        raise ValueError("Resume config mismatch")
    R.write_json(conf,config)
    win=R.Window()
    win.keys=[0]
    pool_key=group=None
    tic=time.monotonic()
    records=[]
    while step<until:
        local=step-END
        if local%8==0:
            resources("gpu")
        if group!=local//UPDATES:
            group=local//UPDATES
            shard=OUT/f"rooms-{group}.npz"
            proof=shard.with_suffix(".json")
            if not proof.exists():
                raise FileNotFoundError(f"Run --prepare before training: {proof}")
            assert digest(shard)==json.loads(proof.read_text())["sha256"]
            win.shards={0:R.load_shard(shard)}
            win.counts=[len(win.shards[0]["room"])]
        if pool_key!=local//512:
            pool_key=local//512
            speech=SegmentSpeech(ordered[pool_key*256:pool_key*256+256])
            file_ids=np.array([config["training_files"].index(k) for k in speech.names])
        wave,xyz,y,crops,ids,angle,perm=pairs(np.random.default_rng([730120,step]),speech,win,render,step)
        m=R.mpe_batch(xyz).astype("f4")
        x=feat(wave)
        a,ha=grad(w,x[:16],m[:16],empty,y[:16],np.float32(1))
        b,hb=grad(w,x[16:],m[16:],empty,y[16:],np.float32(1))
        lr=np.float32(R.lr_at(PLAN,1,step))
        w,mom=apply(w,mom,avg(ha,hb),lr)
        if not np.isfinite(float(a)+float(b)):
            raise FloatingPointError(step)
        records.append(np.column_stack((file_ids[crops[:,0]],crops[:,1],ids,angle,np.full(16,len(perm)),y[:16,0],y[16:,0])))
        step+=1
        if step%1024==0 or step==until:
            scores={}
            for k,(xx,mm,yy,tt) in panels.items():
                logits=[pred(w,xa,ma,empty) for xa,ma in zip(np.split(xx,4),np.split(mm,4))]
                scores[k]=measure(list(map(np.concatenate,zip(*logits))),yy,tt)
            wall=elapsed+time.monotonic()-tic
            with R.atomic_output(OUT/f"draws-{step}.npz","wb") as f:
                np.savez_compressed(f,draws=np.concatenate(records))
            records=[]
            R.tree_save(OUT/f"weights-{step}.npz",w)
            R.write_json(OUT/f"step-{step}.json",dict(step=step,lr=float(lr),panels=scores,gpu_wall_seconds=wall))
            R.tree_save(path,(w,mom,np.int32(step),np.float32(wall)))
            print(step,[scores[f"held_{c}ch_clean"]["hits"] for c in (4,6,8)],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--until",type=int,default=END+GROUPS*UPDATES)
    a=p.parse_args()
    if a.prepare:
        prepare()
    else:
        with ExitStack() as locks:
            for name in ("large-gpu.lock","dicow-second-gpu.lock"):
                f=locks.enter_context((R.ART/name).open("rb"))
                fcntl.flock(f,fcntl.LOCK_EX)
            train(a.until)
