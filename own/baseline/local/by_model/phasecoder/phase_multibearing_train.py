"""Train the transfer Small on matched direction pairs with full and early room responses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_multibearing_rooms import BASE_ID
from phase_pipeline_subset import make_bank
from phase_pipeline_train import PLAN, independent_rooms
from phase_room_continue import SegmentSpeech, R, RUN, resources, digest
from phase_reference import public
from phase_scratch import functions
from phase_factorial import measure
import jax
import jax.numpy as jnp
import numpy as np

PARENT = RUN/"paired-rotation"/"resume.npz"
START = 21504
BLOCK = 1024


def load_rooms(cache, first, count=48):
    bank={c:[] for c in range(3,9)}
    hashes={}
    for rid in range(BASE_ID+first,BASE_ID+first+count):
        path=cache/f"{rid}.npz"
        proof=json.loads(path.with_suffix(".json").read_text())
        if digest(path)!=proof["sha256"]: raise ValueError(path)
        hashes[str(rid)]=proof["sha256"]
        with np.load(path) as z:
            xyz, offsets, flat=z["xyz"],z["offsets"],z["rir"]
            c=len(xyz)
            ends=np.cumsum(z["lengths"]*c)
            ir=[v.reshape(c,-1) for v in np.split(flat,ends[:-1])]
            for a in range(0,len(ir),2):
                bank[c].append((rid,a,xyz,offsets[a:a+2],ir[a:a+2]))
    return bank,hashes


def draw(bank,speech,step,drop_windows=None):
    rng=np.random.default_rng([92037,step])
    c=int(rng.integers(3,9))
    dry,crops=speech.draw(rng,R.LH-1)
    ids=rng.integers(len(bank[c]),size=16)
    wave_filter=np.zeros((32,c,R.LH),"f2")
    coords=[]; targets=[]; meta=[]
    replay = step >= 4096
    # Pair early and full views of the same speech/bearing pair in the second phase.
    # A common frame rotation across all four views preserves the physical microphone delays.
    if replay:
        ids[1::2]=ids[::2]
        dry[1::2]=dry[::2]
        crops[1::2]=crops[::2]
    full=np.tile([False,True],8) if replay else rng.random(16)<.75
    dropped=rng.random(16)<.05
    if replay:
        dropped[1::2]=dropped[::2]
        angles=np.repeat(rng.uniform(-np.pi,np.pi,8),2)
    for i,key in enumerate(ids):
        rid,a,xyz,offsets,irs=bank[c][key]
        # Both bearings see the identical voice, array and propagation stage.
        for j,(src,h) in enumerate(zip(offsets,irs)):
            n=h.shape[1] if full[i] else min(h.shape[1],int(np.ceil(40+np.linalg.norm(xyz-src,axis=1).min()*R.FS/343+.05*R.FS)))
            wave_filter[2*i+j,:,:n]=h[:,:n]
            meta.append((rid,a+j,crops[i,0],crops[i,1],int(full[i]),int(dropped[i])))
        if replay:
            co,si=np.cos(angles[i]),np.sin(angles[i])
            basis=np.array([[co,si,0],[-si,co,0],[0,0,1]])
            offsets=offsets @ basis
            xyz=xyz @ basis
        coords.extend((xyz,xyz))
        targets.extend(offsets)
    coords=np.stack(coords)
    lab,truth=R.source_targets(np.stack(targets))
    mask = dropped.repeat(2) if drop_windows is None else np.asarray(drop_windows,dtype=bool)
    if mask.shape != (len(lab),):
        raise ValueError("Expected one speech-drop decision per waveform")
    metadata = np.array(meta,dtype="i4")
    metadata[:,5] = mask
    lab[mask]=(37,17,12)
    return (dict(spc=(dry.astype("f4")/32768).repeat(2,axis=0),rir=wave_filter,
                 keep_s=(~mask).astype("f4")),R.mpe_batch(coords).astype("f4"),lab,metadata)


def distilled_gradient(ctx):
    """Research-only auxiliary supervision on the actual reverberant input; all three native heads remain."""
    from flax import nnx
    import optax
    hp,g,_,rest,_=ctx
    cu,h,_,_=R.import_official()
    teacher=cu.load_model(checkpoint_path=Path(R.tb.CKPT),hparams=h.HParams())
    @jax.jit
    def grad(w,x,m,unused,y,factor):
        a,d,e,z=R.forward_logits(teacher,x,m)
        teacher_heads=(a,e,d)
        def objective(params):
            a,d,e,latent=R.forward_logits(nnx.merge(g,params,rest),x,m)
            value=0.
            for i,(student,target,weight) in enumerate(zip((a,e,d),teacher_heads,(1.,1.,.5))):
                hard=optax.softmax_cross_entropy_with_integer_labels(student,y[:,i])
                q=jax.nn.softmax(target/2)
                kl=(q*(jax.nn.log_softmax(target/2)-jax.nn.log_softmax(student/2))).sum(-1)
                value+=weight*(hard+2*kl)
            align=optax.cosine_distance(latent,z,epsilon=1e-8)
            return (value+align).mean()
        return jax.value_and_grad(objective)(w)
    return grad


def run(out,cache,until,distill_parent=None):
    resources("gpu",start=True)
    if jax.default_backend()!="gpu": raise ValueError("CUDA required")
    jax.config.update("jax_default_matmul_precision","highest")
    out.mkdir(parents=True,exist_ok=True)
    hp,g,w,other,u=ctx=public()
    pred,grad,apply,tx=functions(ctx,"reference")
    if distill_parent:
        grad=distilled_gradient(ctx)
    render=R.make_fns(g,other,hp,u)["wave"]
    feat=jax.jit(lambda wave:u.get_mag_phase_features(wave,hparams=hp))
    mean=jax.jit(lambda a,b:jax.tree.map(lambda x,y:(x+y)*.5,a,b))
    empty=jnp.zeros((16,1))
    state=out/"resume.npz"
    w,mom,n,wall=R.tree_load(state if state.exists() else (distill_parent or PARENT),(w,tx.init(w),np.int32(0),np.float32(0)))
    step=int(n)-START
    if step<0 or (not state.exists() and step!=(12288 if distill_parent else 0)): raise ValueError("Unexpected parent")
    prior=float(wall) if state.exists() else 0.
    files=R.libri_files("train-clean-100")
    files=[files[i] for i in np.random.default_rng(80913).permutation(len(files))]
    config=dict(parent=digest(distill_parent or PARENT),code=digest(Path(__file__)),rooms_code=digest(Path(__file__).with_name("phase_multibearing_rooms.py")),
                stage="transfer clean",batch=32,accumulation=2,micro=16,schedule=PLAN,files=[f.stem for f in files],seed=92037)
    config["four_view_start"]=4096
    if distill_parent:
        config.update(stage="modified transfer, paired-reverb distillation",teacher_roster="53c4e4fa4618c54f8e656d82b8ab6d3543d04d5429788932a9c9ada776b5f707",
                      first_step=12288,objective="native weighted CE + 0.5*T^2 KL(T=2) on three heads + spatial cosine distance")
    if (out/"config.json").exists():
        saved=json.loads((out/"config.json").read_text())
        predecessor=dict(config,code="5753fe7098e6f348c0430a2dcc91720f2a01cdd7bea99f32dc153c25d64b1e6f")
        del predecessor["four_view_start"]
        if saved==predecessor and step<=4096:
            R.write_json(out/"config-first-4096.json",saved)
        elif saved==dict(config,code="93ba0fc355590a72377869999164f7ea1a8ff2de891c1559b36bc60b52a1129d") and not distill_parent:
            R.write_json(out/"config-four-view.json",saved)
        elif saved==dict(config,code="46a435378f8c703a87c576d8b8180c40eece420923f96cda11e25ba75b8226ba"):
            R.write_json(out/"config-before-drop-api.json",saved)
        elif saved!=config:
            raise ValueError("Configuration changed")
    R.write_json(out/"config.json",config)
    evals,_=make_bank()
    held=independent_rooms(render)
    held.update({k:evals[k] for k in ("array","new_room","utterance")})
    panels={k:(np.array(feat(v)),R.mpe_batch(m).astype("f4"),y,t) for k,(v,m,y,t) in held.items()}
    def evaluate():
        result={}
        for k,(x,m,y,t) in panels.items():
            logits=[pred(w,x[i:i+16],m[i:i+16],empty) for i in range(0,len(y),16)]
            result[k]=measure(list(map(np.concatenate,zip(*logits))),y,t)
        return result
    if not (out/"initial.json").is_file(): R.write_json(out/"initial.json",evaluate())
    then=time.monotonic()
    while step<until:
        block=step//BLOCK
        # Slide across 48 different rooms every 1024 updates. New blocks never wrap.
        if block<4:
            bank,hashes=load_rooms(cache,48*block)
        else:
            bank,hashes=load_rooms(cache,48*((block-4)//2),192)
        ordered=[files[(block*256+i)%len(files)] for i in range(256)]
        speech=SegmentSpeech(ordered)
        stop=min(until,(block+1)*BLOCK)
        records=[]; losses=[]; wait=0.
        with ThreadPoolExecutor(1) as producer:
            future=producer.submit(draw,bank,speech,step)
            while step<stop:
                if step%128==0: resources("gpu")
                tick=time.monotonic()
                batch,m,y,meta=future.result()
                wait+=time.monotonic()-tick
                if step+1<stop: future=producer.submit(draw,bank,speech,step+1)
                x=feat(render(batch))
                a,ha=grad(w,x[:16],m[:16],empty,y[:16],np.float32(1))
                b,hb=grad(w,x[16:],m[16:],empty,y[16:],np.float32(1))
                lr=R.lr_at(PLAN,1,START+step)
                w,mom=apply(w,mom,mean(ha,hb),np.float32(lr))
                value=float((a+b)*.5)
                if not np.isfinite(value): raise FloatingPointError(step)
                losses.append(value)
                records.append(meta)
                step+=1
        panel_scores=evaluate()
        jax.block_until_ready(w)
        elapsed=prior+time.monotonic()-then
        with R.atomic_output(out/f"draws-{step}.npz","wb") as f:
            np.savez_compressed(f,draws=np.stack(records),utterances=np.array(speech.names),loss=np.array(losses))
        R.write_json(out/f"step-{step}.json",dict(step=step,absolute_step=START+step,lr=lr,loss=np.mean(losses).item(),
            sample_exposure=(step-(12288 if distill_parent else 0))*32,rooms=hashes,elapsed_training_s=elapsed,host_batch_wait_s=wait,panels=panel_scores))
        R.tree_save(out/f"weights-{step}.npz",w)
        R.tree_save(state,(w,mom,np.int32(START+step),np.float32(elapsed)))
        print(step,[panel_scores[f"held_{c}ch_clean"]["hits"] for c in (4,6,8)],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path); ap.add_argument("rooms",type=Path); ap.add_argument("--until",type=int,required=True)
    ap.add_argument("--distill-parent",type=Path,help="Separate research output, initialized from clean local step 12288")
    a=ap.parse_args()
    run(a.out,a.rooms,a.until,a.distill_parent)
