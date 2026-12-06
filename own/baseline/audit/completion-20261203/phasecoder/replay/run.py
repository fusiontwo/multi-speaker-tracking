"""Insert read-only checkpoint observations around the unchanged historical compiled optimizer step."""
import hashlib
import json
import os
import signal
from pathlib import Path
import sys
import tempfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
orig=ROOT/"recipes/phasecoder_1p5m_gates_20261202.py"
prior=ROOT/"audit/phasecoder-continuous-rotation"
digest=hashlib.sha256(orig.read_bytes()).hexdigest()
assert digest==json.loads((prior/"cpu-equivalence.json").read_bytes())["recipe_sha256"]
baseline=json.loads((prior/"result.json").read_bytes())
hist={r["step"]:r for r in baseline["history"]}
sys.path[:0]=[str(HERE),str(orig.parent)]
import observe
import recovery
from components import intervention
import jax
import optax

binding=dict(recipe=digest, reference=recovery.file_hash(prior/"result.json"),
             observer=recovery.file_hash(HERE/"observe.py"), intervention=recovery.file_hash(HERE/"components/intervention.py"), driver=recovery.file_hash(Path(__file__)),
             recovery=recovery.file_hash(HERE/"recovery.py"), jax=jax.__version__, optax=optax.__version__,
             device=jax.devices()[0].device_kind, xla_flags=os.environ.get("XLA_FLAGS"))
controlled = os.environ.get("P15_CONTROLLED_ON_DIVERGENCE") == "1"
if controlled:
    binding["controlled_on_divergence"] = True
# A durable terminal cursor can outlive an interruption between the last two publications.
if (HERE/"complete.json").exists() or ((HERE/"cursor.json").is_file() and
        json.loads((HERE/"cursor.json").read_bytes())["step"] == 16000):
    import phasecoder_1p5m_retrain_20261202 as release
    recovery.publish_terminal(HERE,release,binding)
    sys.exit(0)
attempt=Path(tempfile.mkdtemp(prefix="attempt-",dir=HERE))
observe.attempt=attempt
stop_requested=False

def request_stop(signum,frame):
    global stop_requested
    stop_requested=True

if controlled:
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGUSR1,request_stop)

def restore(release,params,state,rng,geometry):
    k,params,state,history,events=recovery.load(HERE,release,binding,params,state,rng,geometry)
    observe.events.update(events)
    if k>=0:
        observe.previous=(params,state)
    pending=json.loads((HERE/"cursor.json").read_bytes()).get("pending_losses",[]) if k>=0 else []
    return k,params,state,history,pending

def save(release,k,params,state,rng,geometry,history,pending=()):
    recovery.save(HERE,attempt,release,binding,k,params,state,rng,geometry,history,observe.events,pending)
    if k==16000:
        recovery.publish_terminal(HERE,release,binding)
        raise SystemExit(0)
    if stop_requested:
        raise SystemExit(75)

def compare(row):
    ref=hist[row["step"]]
    errors={}
    for group in ("circle_correct","arbitrary_correct"):
        for key in ("hits10","emitted","full_hits10","mae"):
            if abs(row[group][key]-ref[group][key])>1e-10:
                errors[group+"."+key]=[row[group][key],ref[group][key]]
    if row["step"] and abs(row["train_loss"]-ref["train_loss"])>1e-6:
        errors["train_loss"]=[row["train_loss"],ref["train_loss"]]
    with (HERE/"trajectory.jsonl").open("a") as f:
        print(json.dumps(dict(step=row["step"],attempt=attempt.name,differences=errors)),file=f)
    if controlled:
        row["historical_comparison"] = errors
    elif errors:
        raise RuntimeError("Replay differs from archived trajectory; see trajectory.jsonl")

s=orig.read_text()
start="        hist, losses, t0 = [], [], time.time()\n        for k in range(steps + 1):"
assert s.count(start)==1
s=s.replace(start,"        resume_step,params,st,hist,losses = replay_restore(R,params,st,rng,geometry_rng)\n"
                  "        t0 = time.time()\n        for k in range(max(0,resume_step),steps+1):")
anchor="            if k % 1000 == 0 or k == steps:\n                h = continuous_eval(params, k) if continuous else heldout(params)"
assert s.count(anchor)==1
s=s.replace(anchor,"            if k!=resume_step:\n                replay_observe(k, params, st, predict_both, cohorts, locals(), R.CFG['adamw']['b1'],replay_components)\n"
                   +anchor.replace("if k % 1000 == 0 or k == steps:", "if k!=resume_step and (k % 1000 == 0 or k == steps):"))
mark="            training_bank = bank\n"
assert s.count(mark)==1
s=s.replace(mark,"            if k>0 and k!=resume_step and (k%1000==0 or replay_early(k)):\n"
                 "                replay_save(R,k,params,st,rng,geometry_rng,hist,losses)\n"+mark)
line="                hist.append(row)\n                if continuous:"
assert s.count(line)==1
s=s.replace(line,"                replay_compare(row)\n"+line)
# Read-only class/logit observations on the two registered evaluation cohorts.
instrument = '            def continuous_eval(params, k):'
assert s.count(instrument) == 1
s = s.replace(instrument, '''            @jax.jit
            def score_logits(p, wave, coords):
                model = nnx.merge(gd, p, rest)
                return R.forward_logits(model, ut.get_mag_phase_features(wave, hparams=hp), coords * ms)[0]

            def continuous_eval(params, k):
                summary = {}
                for cohort, (wave, coords) in cohorts.items():
                    logits = np.concatenate([np.asarray(score_logits(params, wave[i:i+B], coords[i:i+B]))
                                             for i in range(0, len(wave), B)])
                    pred = logits.argmax(axis=1)
                    target = te[3][:, 0]
                    counts = np.bincount(pred, minlength=logits.shape[1])
                    summary[cohort] = dict(class_counts=counts.tolist(), class23_share=float(counts[23]/len(pred)),
                                           correct_class_logit=float(np.mean(logits[np.arange(len(pred)), target])),
                                           correct_class_target_counts=np.bincount(target, minlength=logits.shape[1]).tolist())
                with (dest/'class-logits.jsonl').open('a') as output:
                    print(json.dumps(dict(step=k, cohorts=summary)), file=output, flush=True)
''')
arm=baseline["config"]
os.environ["P15_CONTINUOUS_DIR"]=str(attempt)
sys.argv=[str(orig),"gate3d",json.dumps([arm])]
transformed=compile(s,str(orig),"exec")
if "--check-entry" in sys.orig_argv:
    print("Validated native replay entry",digest)
    attempt.rmdir()
    sys.exit(0)
exec(transformed,dict(__name__="__main__",__file__=str(orig),replay_observe=observe.check,
                      replay_compare=compare,replay_components=intervention.compare,replay_restore=restore,replay_save=save,
                      replay_early=lambda k:controlled and (k==1 or stop_requested)))
