"""From-scratch B512 clean candidate with 4M fixed snippets and a rolling inter-room shuffle."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_pipeline_stream import room, NROOMS, SNIPPETS, SEED
from phase_pipeline_train import independent_rooms, PLAN, measured_gpu
from phase_room_continue import RUN, R, resources, digest
from phase_scratch import functions
from phase_factorial import measure
from phase_reference import public
from phase_room_cache import cached_block
import jax
import jax.numpy as jnp
import numpy as np
import soundfile as sf

MICRO=32
WINDOW=16
PER_BLOCK=16
# After the measured 256-update pilot, spread the remaining distinct rooms across the clean horizon.
# The last shuffle window contains the last (possibly short) block of the full 750k-room population.
WARM_END=256
FINAL_FIRST=(NROOMS+31)//32-WINDOW

def block_at(step):
    if step<WARM_END: return step//PER_BLOCK
    return 16 + (step-WARM_END)*(FINAL_FIRST-16)//(670000-1-WARM_END)

def next_boundary(step):
    if step<WARM_END: return (step//PER_BLOCK+1)*PER_BLOCK
    length=670000-1-WARM_END
    parts=FINAL_FIRST-16
    return min(670000,WARM_END+((block_at(step)-16+1)*length+parts-1)//parts)
# Broaden acoustic replay after the initial warm-up. The active window still visits
# every RIR. Only the deterministic replay sample is bounded, so a resume can
# rebuild exactly the same set of features in a temporary directory.
REPLAY_START = 2048
REPLAY_BLOCKS = 48


def replay_priority(index):
    return hashlib.sha256(f"phasecoder-acoustic-replay-712-{index}".encode()).digest()


def replay_blocks(active_first):
    start = block_at(REPLAY_START)
    visited = [*range(REPLAY_BLOCKS), *range(start, active_first)]
    return sorted(sorted(visited, key=replay_priority)[:REPLAY_BLOCKS])


PREFILLED=tuple((RUN/name/f"rooms-{n}.npz",start+n*32) for name,start in
                (("native-rooms",550000),("paired-rotation",710000)) for n in range(8))
ROOM_ORDER=np.concatenate(([rid+i for _,rid in PREFILLED for i in range(32)],
    np.setdiff1d(np.arange(NROOMS),[rid+i for _,rid in PREFILLED for i in range(32)])))


def read_crop(slot,files):
    rng=np.random.default_rng([SEED,int(slot),41])
    while True:
        file=files[rng.integers(len(files))]
        with sf.SoundFile(file) as f:
            assert f.samplerate==R.FS and f.channels==1
            if len(f)<R.FRAME: continue
            offset=int(rng.integers(len(f)-R.FRAME+1))
            start=max(0,offset-R.LH+1)
            f.seek(start)
            seg=f.read(offset+R.FRAME-start,dtype="int16")
            ctx=np.zeros(R.CTX,"f4")
            ctx[-len(seg):]=seg.astype("f4")/32768
            return ctx, file.stem,offset


def read_block(block,pool):
    """Immutable compact shards contain the original f16 samples of all selected mics."""
    t=time.monotonic()
    block %= NROOMS//32 + bool(NROOMS%32)
    start=32*block
    ids=ROOM_ORDER[start:start+32].tolist()
    if block<len(PREFILLED):
        path,_=PREFILLED[block]
        sh=R.load_shard(path)
        assert sh["room"][::2].tolist()==ids
        rooms=[]
        for e,rid in enumerate(ids):
            c=3+rid%6
            ij=(2*e,2*e+1)
            filters=[sh["rir"][sh["off"][i]:sh["off"][i+1]].reshape(8,-1)[:c] for i in ij]
            rooms.append((rid,sh["mics"][2*e,:c],sh["src"][list(ij)],filters))
        origin="existing_calibrated"
    else:
        rooms=[]
        for rid,rec in pool.map(room,ids):
            c=3+rid%6
            rooms.append((rid,rec["mics"][:c],rec["srcs"],[h[:c] for h in rec["rirs"]]))
        origin="cold_generated"
    return rooms,dict(block=block,origin=origin,read_or_generate_s=time.monotonic()-t)


def fill(loaded,files,render,feature):
    rooms,proof=loaded
    batches={c:[] for c in range(3,9)}
    ingredients=[]
    t=time.monotonic()
    for rid,mic,sources,hs in rooms:
        xyz=mic-mic.mean(0)
        targets,_=R.source_targets(sources-mic.mean(0))
        for k,h in enumerate(hs):
            ident=rid*2+k
            rir_hash=hashlib.sha256(h.tobytes()).hexdigest()
            for slot in range(ident,SNIPPETS,2*NROOMS):
                ctx,utt,off=read_crop(slot,files)
                supported=R.target_reaches_frame(ctx,h)
                batches[len(mic)].append((slot,ctx,h,xyz,targets[k] if supported else (37,17,12)))
                ingredients.append((slot,utt,off,rir_hash))
    proof.update(crop_s=time.monotonic()-t,ingredients=ingredients)
    ready={}
    total_bytes=0
    process=time.monotonic()
    for c,entries in batches.items():
        if not entries: continue
        x=[];m=[];y=[];ids=[]
        for i in range(0,len(entries),16):
            part=entries[i:i+16]
            # Pad the last batch to reuse one compiled kernel per channel count.
            group=part+[part[-1]]*(16-len(part))
            h=np.zeros((16,c,R.LH),"f2")
            for j,(_,_,v,_,_) in enumerate(group): h[j,:,:v.shape[-1]]=v
            wave=render(dict(spc=np.stack([v[1] for v in group]),rir=h,keep_s=np.ones(16,"f4")))
            x.extend(np.asarray(feature(wave))[:len(part)])
            ids.extend(v[0] for v in part);y.extend(v[4] for v in part)
            m.extend(R.mpe_batch(np.stack([v[3] for v in part])).astype("f4"))
        ready[c]=tuple(map(np.asarray,(ids,x,m,y)))
        total_bytes+=sum(v.nbytes for v in ready[c])
    proof.update(render_stft_h2d_return_s=time.monotonic()-process,resident_bytes=total_bytes)
    return ready,proof


def run(out,until,cache=None,mode="hybrid"):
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
    if (out/"config.json").exists():
        saved=json.loads((out/"config.json").read_text())
        predecessor = {k: v for k, v in config.items() if k != "acoustic_replay"}
        if saved == dict(predecessor, code="a22e91db101ad628eb19ef98e58e43cebf4b167d491ded041bd10d7ef171a532"):
            R.write_json(out/"config-before-room-replay.json", saved)
        elif saved==dict(predecessor,code="7eb3a7cd2cdf647ae070da465cc702f702fab0f5980f73a76df95321ddf53135"):
            R.write_json(out/"config-before-compact-cache.json",saved)
        elif saved!=config: raise ValueError("Resume identity changed")
    R.write_json(out/"config.json",config)
    state=out/"resume.npz"
    n=0;prev=0.
    if state.exists():
        w,mom,n,prev=R.tree_load(state,(w,mom,np.int32(0),np.float32(0)))
    step=int(n)
    if step>=until: return
    held=independent_rooms(render)
    panels={k:(np.asarray(feature(wave)),R.mpe_batch(xyz).astype("f4"),lab,truth) for k,(wave,xyz,lab,truth) in held.items()}
    zero={c:np.asarray(feature(np.zeros((1,4000,c),"f4")))[0] for c in range(3,9)}
    def evaluate():
        result={}
        for k,(x,m,y,t) in panels.items():
            logits=[pred(w,x[i:i+MICRO],m[i:i+MICRO],empty) for i in range(0,len(y),MICRO)]
            result[k]=measure(list(map(np.concatenate,zip(*logits))),y,t)
        return result
    if step==0: R.write_json(out/"initial.json",evaluate())
    sys.path[:]=[p for p in sys.path if "followup-20261205" not in p]
    then=time.monotonic()
    with ExitStack() as stack:
        pool=stack.enter_context(ProcessPoolExecutor(4,mp_context=multiprocessing.get_context("spawn")))
        producer=stack.enter_context(ThreadPoolExecutor(1))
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
        first=block_at(step)
        working=[materialize(i,load(i)) for i in range(first,first+WINDOW)]
        replay = {}
        while step<until:
            index=block_at(step)
            if step >= REPLAY_START and not replay:
                replay = {i: materialize(i,load(i)) for i in replay_blocks(index)}
            sampled_replay = list(replay)
            stop=min(until,next_boundary(step),REPLAY_START if step < REPLAY_START else until)
            tick=time.monotonic()
            advance = stop < until and block_at(stop) != index
            future=producer.submit(load,index+WINDOW) if advance and mode!="online" else None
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
                w,mom=apply(w,mom,avg(gradients),np.float32(lr))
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
                pipeline_mode=mode,replayed_blocks=sampled_replay,training_session_s=elapsed,sample_exposure=step*512,update_s=update_s,host_wait_s=host,
                grad_and_h2d_s=compute,optimizer_s=opt_time,cold_wait_s=wait,cache_fill_s=fill_s,
                checkpoint_s=ck,gpu_snapshot=measured_gpu(),peak_device_bytes=jax.devices()[0].memory_stats()["peak_bytes_in_use"]))
            if step==until or step%512==0: R.tree_save(out/f"weights-{step}.npz",w)
            print(step,np.mean(logs),[metrics[f"held_{c}ch_clean"]["hits"] for c in (4,6,8)],flush=True)
            resources("gpu")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("--until",type=int,required=True)
    p.add_argument("--cache",type=Path)
    p.add_argument("--mode",choices=("hybrid","online","precomputed"),default="hybrid")
    a=p.parse_args()
    if a.mode=="precomputed" and a.cache is None: p.error("--precomputed mode requires --cache")
    run(a.output,a.until,a.cache,a.mode)
