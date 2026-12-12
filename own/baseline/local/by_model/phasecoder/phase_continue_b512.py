"""Continue the frozen B512 Small run on its expanding deterministic RIR population."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.special import entr, softmax
from phase_shuffle_train import (
    MICRO, NROOMS, PER_BLOCK, PLAN, PREFILLED, REPLAY_BLOCKS, REPLAY_START,
    R, RUN, SEED, SNIPPETS, WINDOW, block_at, cached_block, digest,
    fill, functions, independent_rooms, measure, measured_gpu, next_boundary,
    public, read_block, replay_blocks, resources,
)

MILESTONES = (5000, 10000, 25000, 50000)

def run(out,until,cache=None,mode="hybrid",workers=4):
    resources("gpu",start=True)
    if jax.default_backend()!="gpu" or float(os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"])>.15: raise ValueError("GPU lease")
    if not 0<until<=670000: raise ValueError(until)
    jax.config.update("jax_default_matmul_precision","highest")
    hp,g,w,r,u=ctx=public(712)
    pred,grad,apply,tx=functions(ctx,"reference")
    render=R.make_fns(g,r,hp,u)["wave"]
    feature=jax.jit(lambda v:u.get_mag_phase_features(v,hparams=hp))
    empty=jnp.zeros((MICRO,1))
    plus=jax.jit(lambda a,b:jax.tree.map(jnp.add,a,b))
    avg=jax.jit(lambda a:jax.tree.map(lambda v:v*(MICRO/512),a))
    mom=tx.init(w)
    out.mkdir(exist_ok=True,parents=True)
    files=R.libri_files("train-clean-100")
    config=dict(seed=712,micro=MICRO,batch=512,plan=PLAN,crop_seed=SEED,slot_population=SNIPPETS,
                rir_population=2*NROOMS,window=WINDOW,updates_per_block=PER_BLOCK,files=[f.stem for f in files],
                code=digest(Path(__file__)),prefill={str(p.relative_to(RUN)):digest(p) for p,_ in PREFILLED})
    config["acoustic_replay"] = dict(start=REPLAY_START, blocks=REPLAY_BLOCKS)
    if not (out/"resume.npz").is_file() or not (out/"config.json").is_file():
        raise ValueError("Copy the parent resume.npz and config.json into the continuation directory")
    if (out/"config.json").exists():
        saved=json.loads((out/"config.json").read_text())
        if saved == dict(config, code="f3c37ac2eb5277e356dc055bcd993179adbccc463f283d3290e7d4576034d716"):
            R.write_json(out/"config-before-milestones.json", saved)
        elif saved!=config: raise ValueError("Resume identity changed")
    R.write_json(out/"config.json",config)
    state=out/"resume.npz"
    n=0;prev=0.
    if state.exists():
        w,mom,n,prev=R.tree_load(state,(w,mom,np.int32(0),np.float32(0)))
    step=int(n)
    if step>=until: return
    if int(mom[0].count) != step:
        raise ValueError("AdamW count differs from completed sampler updates")
    norms = jax.jit(lambda gradient, old, new: (
        optax.global_norm(gradient),
        optax.global_norm(jax.tree.map(jnp.subtract, new, old)),
    ))
    held=independent_rooms(render)
    panels={k:(np.asarray(feature(wave)),R.mpe_batch(xyz).astype("f4"),lab,truth) for k,(wave,xyz,lab,truth) in held.items()}
    zero={c:np.asarray(feature(np.zeros((1,4000,c),"f4")))[0] for c in range(3,9)}
    def evaluate():
        result={}
        for k,(x,m,y,t) in panels.items():
            logits=[pred(w,x[i:i+MICRO],m[i:i+MICRO],empty) for i in range(0,len(y),MICRO)]
            heads = list(map(np.concatenate, zip(*logits)))
            result[k] = measure(heads, y, t)
            active = y[:, 0] != 37
            azimuth = heads[0][active, :37]
            result[k]["direction_entropy_nats"] = float(entr(softmax(azimuth, axis=1)).sum(1).mean())
            angles = R.grids()[0][azimuth.argmax(axis=1)]
            result[k]["direction_only_acc10"] = float((np.abs((angles-t[active, 0]+180)%360-180)<=10).mean())
        return result
    if step==0: R.write_json(out/"initial.json",evaluate())
    sys.path[:]=[p for p in sys.path if "followup-20261205" not in p]
    then=time.monotonic()
    with ExitStack() as stack:
        pool=stack.enter_context(ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn")))
        producer=stack.enter_context(ThreadPoolExecutor(3))
        sampler=stack.enter_context(ThreadPoolExecutor(1))
        def materialize(i,loaded):
            arrays,proof=fill(loaded,files,render,feature)
            path=out/f"block-{i}.json"
            if path.exists():
                assert json.loads(path.read_text())["ingredients"]==[list(v) for v in proof["ingredients"]]
            else: R.write_json(path,proof)
            return arrays
        def load(i):
            period=(NROOMS+31)//32
            key=i%period
            return cached_block(key,cache,lambda:read_block(i,pool),require=mode=="precomputed",write_missing=False)
        # Keep three upcoming blocks in flight so a single long-RT60 room does
        # not idle the whole process pool at each 32-room boundary.
        upcoming = {}
        def prefetch(first_needed):
            if mode != "online":
                last = min(first_needed + 3, block_at(until - 1) + WINDOW)
                for i in range(first_needed, last):
                    if i not in upcoming:
                        upcoming[i] = producer.submit(load, i)
        first=block_at(step)
        prefetch(first + WINDOW)
        working=[materialize(i,load(i)) for i in range(first,first+WINDOW)]
        replay = {}
        while step<until:
            index=block_at(step)
            if step >= REPLAY_START and not replay:
                replay = {i: materialize(i,load(i)) for i in replay_blocks(index)}
            sampled_replay = list(replay)
            milestone = next((n for n in MILESTONES if n > step), until)
            stop=min(until,milestone,next_boundary(step),REPLAY_START if step < REPLAY_START else until)
            tick=time.monotonic()
            advance = stop < until and block_at(stop) != index
            future=upcoming.pop(index+WINDOW, None) if advance else None
            # The CPU gathers one microbatch ahead, applying the source dropout AFTER propagation.
            index_by_c={c:[(b[c],i) for b in [*working, *replay.values()] if c in b for i in range(len(b[c][0]))] for c in range(3,9)}
            def sample(s,i):
                rng=np.random.default_rng([129817,s,i])
                c=int(rng.integers(3,9)); entries=index_by_c[c]
                selected=[entries[v] for v in rng.integers(len(entries),size=MICRO)]
                ids,x,m,y=[np.stack([arrays[k][j] for arrays,j in selected]) for k in range(4)]
                silent=rng.random(MICRO)<R.P_SPEECH_DROP
                x[silent]=zero[c]
                y[silent]=(37,17,12)
                return x,m,y,np.stack([ids,y[:,0]],axis=1)
            logs=[];draws=[];host=0.;opt_time=0.;compute=0.
            for s in range(step,stop):
                pending=sampler.submit(sample,s,0)
                gradients=None
                for i in range(512//MICRO):
                    t=time.monotonic()
                    x,m,y,draw=pending.result()
                    host+=time.monotonic()-t
                    if i+1<512//MICRO: pending=sampler.submit(sample,s,i+1)
                    t=time.monotonic()
                    loss,h=grad(w,x,m,empty,y,np.float32(1))
                    gradients=h if gradients is None else plus(gradients,h)
                    logs.append(float(loss))
                    draws.append(draw)
                    compute+=time.monotonic()-t
                t=time.monotonic()
                lr=R.lr_at(PLAN,1,s)
                gradient = avg(gradients)
                previous_weights = w
                w,mom=apply(w,mom,gradient,np.float32(lr))
                if s + 1 == stop:
                    gradient_norm, update_norm = map(float, norms(gradient, previous_weights, w))
                jax.block_until_ready(w)
                opt_time+=time.monotonic()-t
            if not np.isfinite(logs).all(): raise FloatingPointError(stop)
            step=stop
            update_s=time.monotonic()-tick
            t=time.monotonic()
            wait=fill_s=0.
            if advance:
                loaded=future.result() if future is not None else load(index+WINDOW)
                wait=time.monotonic()-t
                prefetch(index + WINDOW + 1)
                t=time.monotonic()
                previous = working.pop(0)
                working.append(materialize(index+WINDOW,loaded))
                if replay:
                    keep = replay_blocks(index + 1)
                    replay[index] = previous
                    replay = {i: replay[i] for i in keep}
                fill_s=time.monotonic()-t
            with R.atomic_output(out/f"draws-{step}.npz","wb") as f:
                np.savez_compressed(f,slot_and_azimuth=np.stack(draws).reshape(-1,512,2),micro_loss=np.array(logs))
            metrics=evaluate()
            elapsed=float(prev)+time.monotonic()-then
            t=time.monotonic()
            R.tree_save(state,(w,mom,np.int32(step),np.float32(elapsed)))
            ck=time.monotonic()-t
            R.write_json(out/f"step-{step}.json",dict(step=step,loss=float(np.mean(logs)),lr=lr,panels=metrics,
                gradient_norm=gradient_norm, parameter_update_norm=update_norm, workers=workers, adam_count=int(mom[0].count),
                pipeline_mode=mode,replayed_blocks=sampled_replay,training_session_s=elapsed,sample_exposure=step*512,update_s=update_s,host_wait_s=host,
                grad_and_h2d_s=compute,optimizer_s=opt_time,cold_wait_s=wait,cache_fill_s=fill_s,
                checkpoint_s=ck,gpu_snapshot=measured_gpu(),peak_device_bytes=jax.devices()[0].memory_stats()["peak_bytes_in_use"]))
            if step==until or step%512==0 or step in MILESTONES: R.tree_save(out/f"weights-{step}.npz",w)
            print(step,np.mean(logs),[metrics[f"held_{c}ch_clean"]["hits"] for c in (4,6,8)],flush=True)
            resources("gpu")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("--until",type=int,required=True)
    p.add_argument("--cache",type=Path)
    p.add_argument("--mode",choices=("hybrid","online","precomputed"),default="hybrid")
    p.add_argument("--workers", type=int, default=4)
    a=p.parse_args()
    if a.workers < 1: p.error("workers must be positive")
    if a.mode=="precomputed" and a.cache is None: p.error("--precomputed mode requires --cache")
    run(a.output,a.until,a.cache,a.mode,a.workers)
