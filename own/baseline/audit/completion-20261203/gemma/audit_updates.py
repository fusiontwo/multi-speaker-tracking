"""Bind committed pilot stages and independently compare actual successive trainable tensors and native Adam counters."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REV=json.loads((HERE/'authorized-access.json').read_bytes())['revision']
corrected='--shared-kv' in sys.argv
run_name='g3-cpu-shared-kv-five-updates' if corrected else 'g3-cpu-bound-five-updates'
RUN=ROOT/'.artifacts/outputs/phasecoder-llm-20261202/gemma-runs'/REV/run_name/'train'
STAGES=RUN.parent/'committed-stages'
STAGES.mkdir(parents=True,exist_ok=True)
roster=json.loads((HERE/'g3-roster.json').read_bytes())['stages']
rows={}
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def verify(live):
    tmp=STAGES/('read-'+str(os.getpid())+'.pt')
    os.link(live,tmp)
    try:
        state=torch.load(tmp,map_location='cpu',weights_only=False,mmap=True)
        step=state['state']['global_step']
        if not step:
            if corrected and not (STAGES/'step-0.pt').exists():
                assert state['revision']==REV and not state['opt']['state']
                os.link(tmp,STAGES/'step-0.pt')
            return
        assert step==state['state']['stage'] and state['revision']==REV
        assert 'rng' in state and 'training_identity' in state
        log=(RUN/'train.jsonl').read_bytes()[:state['log_end']]
        records=[json.loads(x) for x in log.splitlines()]
        assert len(records)==step
        assert all(r['examples']==roster[r['stage']-1]['examples'] for r in records)
        out=STAGES/f'step-{step}.pt'
        if out.exists():
            assert out.stat().st_ino==tmp.stat().st_ino or sha(out)==sha(tmp)
        else:
            os.link(tmp,out)
        groups={k:state[k] for k in ('lora','proj')}
        assert all(torch.isfinite(x).all() for g in groups.values() for x in g.values())
        adam=state['opt']['state']
        counters={int(s['step']) for s in adam.values()}
        assert counters and max(counters)==step and min(counters)>0
        assert all(torch.isfinite(s[k]).all() for s in adam.values() for k in ('exp_avg','exp_avg_sq'))
        previous=STAGES/f'step-{step-1}.pt'
        differences={}
        native_norms={}
        if previous.exists():
            earlier=torch.load(previous,map_location='cpu',weights_only=False,mmap=True)
            for group,reported in [('lora','lora'),('proj','projector')]:
                assert groups[group].keys()==earlier[group].keys()
                changes=[v-earlier[group][name] for name,v in groups[group].items()]
                delta=sum((v.double()-earlier[group][name].double()).square().sum().item() for name,v in groups[group].items())**.5
                native=float(torch.linalg.vector_norm(torch.stack([v.norm() for v in changes])))
                ref=records[-1]['parameter_delta_l2'][reported]
                assert abs(native-ref)<max(1e-7,1e-5*native) and delta>0
                differences[group]=delta
                native_norms[group]=native
        rows[str(step)]=dict(file=str(out.resolve()),sha256=sha(tmp),revision=REV,examples=sum(len(r['examples']) for r in records),
            cumulative_steps=step,adam_counters=sorted(counters),lora_tensors=len(groups['lora']),projector_tensors=len(groups['proj']),
            previous_step_parameter_delta=differences,native_fp32_parameter_delta=native_norms,
            committed_log_sha256=hashlib.sha256(log).hexdigest())
        receipt=(HERE/'kv' if corrected else HERE)/'g3-verified-updates.json'
        old=json.loads(receipt.read_bytes()) if receipt.exists() else {}
        old.update(rows)
        dest=receipt.with_suffix('.pending')
        dest.write_text(json.dumps(old,indent=2)+'\n')
        dest.replace(receipt)
    finally:
        tmp.unlink(missing_ok=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    previous=None
    while True:
        path=RUN/'resume.pt'
        if path.is_file():
            identity=(path.stat().st_ino,path.stat().st_mtime_ns)
            if identity!=previous:
                verify(path)
                previous=identity
        if '5' in rows:
            break
        time.sleep(15)
