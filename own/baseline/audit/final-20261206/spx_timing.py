"""Measure native trainer phases without changing the objective, inputs or model outputs."""
import json
from pathlib import Path
import runpy
import sys
import time

entry=time.time()
d=Path(__file__).resolve().parent
root=d.parent/'completion-20261203/spatex/single'
arm,stage,stop=sys.argv[1:4]
# Advance all native arms in short checkpoint-only slices before their registered evaluation.
# The data stream and evaluation endpoints are the original ones.
if stage=='levels' and stop=='384' and len(sys.argv)==4 and (d/'diverse/corrected/new-speech-dev.json').is_file():
    import subprocess
    base=d.parents[1]/'.artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision'
    # Both placement conditions start from the same Adam 3352 weights and moments.
    # Keep the original 16-scene stream advancing in short matched slices.
    if not (d/'bearing-swap/corrected/fixed-placement-dev.json').exists():
        branches=('single','paired','corrected')
        def run(args):
            proc=subprocess.run([sys.executable,'-IB',*map(str,args)])
            if proc.returncode:raise SystemExit(proc.returncode)
        def read_step(path,key):
            return json.loads(path.read_bytes())[key] if path.exists() else 0
        for n in (8,16,24,32):
            for branch in branches:
                folder=d/'bearing-swap'/branch
                native=base/branch/stage/'progress.json'
                if read_step(folder/'progress.json','updates')<n or (n==32 and not (folder/'swapped-placement-dev.json').exists()):
                    run([d/'diverse_spx.py',branch,'swapped-placement',n])
                if read_step(native,'stage_step')<256+n:
                    run([Path(__file__).resolve(),branch,stage,stop,'--save-until',256+n])
                if n==32 and not (folder/'fixed-placement-dev.json').exists():
                    run([d/'diverse_spx.py',branch,'fixed-placement',n])
    while True:
        steps={a:json.loads((base/a/stage/'progress.json').read_bytes())['stage_step'] for a in ('single','paired','corrected')}
        low=min(steps.values())
        if low>=int(stop)-1:break
        upto=min(low+16,int(stop)-1)
        for branch,step in steps.items():
            if step>=upto:continue
            proc=subprocess.run([sys.executable,'-IB',str(Path(__file__).resolve()),branch,stage,stop,'--save-until',str(upto)])
            if proc.returncode:raise SystemExit(proc.returncode)
    entry=time.time()
sys.path.insert(0,str(d))
from lease import lease_end,room_for_checkpoint
deadline=lease_end()
if arm=='corrected':
    sys.path.insert(0,str(d.parent/'spatex-full-pair-training/direction/corrected'))
    import local
    local.modules()
sys.path.insert(0,str(root))
import functional as f
dest=d/'spx-timing.jsonl'
def event(kind,start,**kw):
    with dest.open('a') as log:
        print(json.dumps(dict(kind=kind,start=start,end=time.time(),arm=arm,stage=stage,stop=stop,**kw)),file=log)
init=True
def entered():
    global init
    if init:
        event('initialization',entry)
        init=False
native=f.train.train_epoch_accumulated
def train(*args,**kwargs):
    entered()
    if not room_for_checkpoint(d,56_100_000):
        event('insufficient_space_for_atomic_checkpoint',time.time())
        raise SystemExit(75)
    if deadline-time.monotonic()<13:
        event('safe_stop_before_update',time.time())
        raise SystemExit(74)
    return native(*args,**kwargs)
f.train.train_epoch_accumulated=train
save=f.s.save_pt
def commit(path,value):
    tick=time.time()
    out=save(path,value)
    event('checkpoint',tick,step=value['stage_step'])
    return out
f.s.save_pt=commit
estimate=f.evaluate
def evaluate(model,*args,**kwargs):
    entered()
    tick=time.time()
    pairs=[]
    def start(mod,ins):
        mark=f.torch.cuda.Event(enable_timing=True)
        mark.record()
        pairs.append([mark])
    def stop(mod,ins,out):
        mark=f.torch.cuda.Event(enable_timing=True)
        mark.record()
        pairs[-1].append(mark)
    with model.register_forward_pre_hook(start),model.register_forward_hook(stop):
        val=estimate(model,*args,**kwargs)
    f.torch.cuda.synchronize()
    event('evaluation',tick,cuda_forward_seconds=sum(a.elapsed_time(b) for a,b in pairs)/1000,forward_count=len(pairs))
    return val
f.evaluate=evaluate
runpy.run_path(str(root/'matched.py'),run_name='__main__')
