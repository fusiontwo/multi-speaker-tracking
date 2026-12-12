"""Native three-head noisy fine-tuning with the matched-bearing clean scene distribution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_multibearing_train import R,public,functions,PLAN,draw,load_rooms,resources,SegmentSpeech,independent_rooms,measure,digest
from phase_pipeline_subset import make_bank
import jax
import jax.numpy as jnp
import numpy as np


def distractor_crop(rng,noise):
    i=int(rng.integers(len(noise)))
    x=noise[i]
    t=int(rng.integers(max(1,len(x)-R.FRAME+1)))
    crop=x[max(0,t-R.LH+1):t+R.FRAME]
    ctx=np.zeros(R.CTX,"f4");ctx[-len(crop):]=crop.astype("f4")/32768
    return ctx,(i,t)


def sample(step,bank,lookup,speech,noise,spread=False):
    rng=np.random.default_rng([71092,step])
    drop_windows = None
    if spread and step >= 8192:
        # Eight of each 160 successive windows have their speech removed, still exactly 5%.
        # Spread negative examples over all five updates irrespective of matched scene grouping.
        count = (2, 2, 2, 1, 1)[(step-8192) % 5]
        drop_windows = np.zeros(32,dtype=bool)
        drop_windows[np.random.default_rng([11793,step]).choice(32,count,replace=False)] = True
    b,m,y,draws=draw(bank,speech,12288+step,drop_windows)
    # For each pair of directions use another source from the SAME room as interferer.
    # Matched early/full views retain the same source and noise crop.
    c=b["rir"].shape[1]
    z=np.zeros_like(b["rir"]);d=np.empty_like(b["spc"])
    ids=np.empty((32,2),"i4")
    for i,(rid,source,_,_,full,_) in enumerate(draws):
        q=(source+2)%8
        xyz,offset,h=lookup[(rid,q)]
        n=h.shape[1] if full else min(h.shape[1],int(np.ceil(40+np.linalg.norm(xyz-offset,axis=1).min()*R.FS/343+.05*R.FS)))
        z[i,:,:n]=h[:,:n]
        if i%4==0: crop,origin=distractor_crop(rng,noise)
        d[i]=crop;ids[i]=origin
    b.update(dsp=d,drir=z,keep_d=(rng.random(8)>=R.P_DIST_DROP).repeat(4).astype("f4"),
             snr=rng.uniform(-5,15,8).repeat(4).astype("f4"))
    return b,m,y,draws,ids


def speech_teacher_gradient(ctx):
    """Keep direction information on speech using the clean counterpart of each noisy input."""
    import optax
    from flax import nnx

    _, graph, _, rest, _ = ctx
    loader, params, _, _ = R.import_official()
    teacher = loader.load_model(checkpoint_path=Path(R.tb.CKPT), hparams=params.HParams())

    @jax.jit
    def grad(weights, features, microphones, clean, labels, unused):
        teacher_az, teacher_dist, teacher_el, _ = R.forward_logits(teacher, clean, microphones)
        has_speech = labels[:, 0] != 37

        def objective(params):
            az, dist, el, _ = R.forward_logits(nnx.merge(graph, params, rest), features, microphones)
            loss = 0.
            for index, (student, target, weight) in enumerate(
                zip((az, el, dist), (teacher_az, teacher_el, teacher_dist), (1., 1., .5))
            ):
                hard = optax.softmax_cross_entropy_with_integer_labels(student, labels[:, index])
                # Preserve relative directional/distance evidence without supervising speech detection with the teacher.
                q = jax.nn.log_softmax(target[:, :-1] / 2.)
                log_p = jax.nn.log_softmax(student[:, :-1] / 2.)
                kl = (jnp.exp(q) * (q - log_p)).sum(axis=1)
                loss += weight * (hard + 2. * kl * has_speech)
            return loss.mean()

        return jax.value_and_grad(objective)(weights)

    return grad


def run(out,cache,parent,until,speech_teacher=False):
    resources("gpu",start=True)
    if jax.default_backend()!="gpu":raise ValueError("CUDA required")
    jax.config.update("jax_default_matmul_precision","highest")
    hp,g,w,other,u=ctx=public()
    pred,grad,apply,tx=functions(ctx,"reference")
    if speech_teacher:
        grad = speech_teacher_gradient(ctx)
    w=R.tree_load(parent,w);mom=tx.init(w)
    out.mkdir(parents=True,exist_ok=True)
    files=R.libri_files("train-clean-100")
    ordered=[files[i] for i in np.random.default_rng(511725).permutation(len(files))]
    config=dict(parent=digest(parent),code=digest(Path(__file__)),draw_code=digest(Path(__file__).with_name("phase_multibearing_train.py")),
                files=[p.stem for p in ordered],esc_sha256=digest(R.ESC_NPZ),native_stage="noisy",batch=32,adam_reset=True,
                schedule=PLAN,dropout=.05,noise_folds=[1,2,3,4],warmup_assumption=PLAN["stage2_warmup"])
    if speech_teacher:
        config.update(native_stage="modified noisy", first_data_block=1,
                      teacher="native 6M on matched speech-only waveform",
                      scene_gain_db=[-28., 0.], gain_seed=581996, spread_negative_start=8192,
                      objective="native CE plus 0.5*T^2 KL on nonempty bins for speech-present samples; T=2")
    if (out/"config.json").exists():
        saved = json.loads((out/"config.json").read_text())
        previous = dict(config,code="d28923f0a30a11a49060142381d3aeb89d570188e3a453cc3638420cf634d25b",draw_code="46a435378f8c703a87c576d8b8180c40eece420923f96cda11e25ba75b8226ba")
        previous.pop("spread_negative_start",None)
        if saved == previous:
            R.write_json(out/"config-before-spread.json",saved)
        elif not speech_teacher and saved == dict(config, draw_code="46a435378f8c703a87c576d8b8180c40eece420923f96cda11e25ba75b8226ba",code="3f030f94187bb4bd9a9dbc0e5427b136e4f082419b081475417b4a399818b40d"):
            R.write_json(out/"config-native-original.json", saved)
        elif saved != config:
            raise ValueError("Changed noisy configuration")
    R.write_json(out/"config.json",config)
    state=out/"resume.npz"
    n=0;elapsed=0.
    if state.exists():w,mom,n,elapsed=R.tree_load(state,(w,mom,np.int32(0),np.float32(0)))
    step=int(n)
    render=R.make_fns(g,other,hp,u)["wave"]
    feature=jax.jit(lambda v:u.get_mag_phase_features(v,hparams=hp))
    @jax.jit
    def noise_power(x,h):
        wave=render(dict(spc=x,rir=h,keep_s=jnp.ones(len(x))))
        return jnp.mean(wave*wave,axis=(1,2))
    mean=jax.jit(lambda a,b:jax.tree.map(lambda x,y:(x+y)*.5,a,b))
    empty=jnp.zeros((16,1));noise=R.load_esc({1,2,3,4})
    held=independent_rooms(render);held["array"]=make_bank()[0]["array"]
    panels={k:(np.asarray(feature(v)),R.mpe_batch(m).astype("f4"),y,t) for k,(v,m,y,t) in held.items()}
    def evaluate():
        result={}
        for k,(x,m,y,t) in panels.items():
            logits=[pred(w,x[i:i+16],m[i:i+16],empty) for i in range(0,len(y),16)]
            result[k]=measure(list(map(np.concatenate,zip(*logits))),y,t)
        return result
    if not state.exists():R.write_json(out/"initial.json",evaluate())
    start=time.monotonic()
    while step<until:
        block=step//1024
        data_block = block + int(speech_teacher)
        bank,hashes=load_rooms(cache,192+48*data_block,192)
        lookup={(rid,a+j):(xyz,offsets[j],ir[j]) for entries in bank.values() for rid,a,xyz,offsets,ir in entries for j in (0,1)}
        speech=SegmentSpeech(ordered[256*data_block:256*(data_block+1)])
        stop=min(until,1024*(block+1));records=[];losses=[];redraws=0
        with ThreadPoolExecutor(1) as worker:
            fut=worker.submit(sample,step,bank,lookup,speech,noise,speech_teacher)
            while step<stop:
                if step%128==0:resources("gpu")
                b,m,y,draws,ids=fut.result()
                if step+1<stop:fut=worker.submit(sample,step+1,bank,lookup,speech,noise,speech_teacher)
                rng=np.random.default_rng([62113,step])
                for attempt in range(32):
                    power=np.asarray(noise_power(b["dsp"],b["drir"]))
                    bad=np.flatnonzero((b["keep_d"]>0)&(power<=1e-12))
                    if not len(bad): break
                    # Redraw a whole matched group, retaining its two bearings and both room responses.
                    for group in np.unique(bad//4):
                        ix=slice(4*group,4*group+4)
                        b["dsp"][ix],ids[ix]=distractor_crop(rng,noise)
                    redraws+=len(bad)
                else:raise ValueError("No audible interferer after 32 draws")
                wave = render(b)
                gain_db = None
                if speech_teacher:
                    # Bracket the 28 dB measured-to-synthetic RMS difference on the independent SOFA fixture.
                    # The entire scene gets one gain per physical pair, preserving SNR, phase and delays.
                    gain_rng = np.random.default_rng([581996, step])
                    gain_db = gain_rng.uniform(-28., 0., 8).repeat(4).astype("f4")
                    wave = wave * jnp.asarray(10. ** (gain_db / 20.))[:, None, None]
                x = feature(wave)
                left, right = empty, empty
                if speech_teacher:
                    clean = feature(render({k: b[k] for k in ("spc", "rir", "keep_s")}))
                    left, right = clean[:16], clean[16:]
                a,ha=grad(w,x[:16],m[:16],left,y[:16],np.float32(1))
                v,hb=grad(w,x[16:],m[16:],right,y[16:],np.float32(1))
                lr=R.lr_at(PLAN,2,step)
                w,mom=apply(w,mom,mean(ha,hb),np.float32(lr))
                loss=float((a+v)*.5)
                if not np.isfinite(loss):raise FloatingPointError(step)
                losses.append(loss)
                fields = [draws, ids, b["keep_d"], b["snr"], power, y]
                if gain_db is not None:
                    fields.append(gain_db)
                records.append(np.column_stack(fields))
                step+=1
        metrics=evaluate();wall=float(elapsed)+time.monotonic()-start
        with R.atomic_output(out/f"draws-{step}.npz","wb") as f:
            np.savez_compressed(f,draws=np.stack(records),utterances=np.array(speech.names),loss=np.array(losses))
        R.write_json(out/f"step-{step}.json",dict(step=step,lr=lr,loss=float(np.mean(losses)),sample_exposure=32*step,
            rooms=hashes,elapsed_training_s=wall,invalid_interferer_draws=redraws,panels=metrics))
        R.tree_save(out/f"weights-{step}.npz",w)
        R.tree_save(state,(w,mom,np.int32(step),np.float32(wall)))
        print(step,[metrics[f"held_{c}ch_noisy"]["hits"] for c in (4,6,8)],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("cache",type=Path)
    p.add_argument("parent",type=Path);p.add_argument("--until",type=int,required=True)
    p.add_argument("--speech-teacher", action="store_true", help="Research-only clean teacher on speech windows")
    a=p.parse_args();run(a.output,a.cache,a.parent,a.until,a.speech_teacher)
