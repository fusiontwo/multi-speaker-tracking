"""Keep the penultimate native checkpoint so both arms can be compared at equal exposure after a resource cutoff."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
DATA=ROOT/'.artifacts/outputs/spatex-fixed4-single-radial-20261203/bounded-epoch-2'
UNIT='spatex-fixed4-single-arm-completion-1203'
STEP=757


def snapshot(arm):
    progress=DATA/arm/'progress.json'
    checkpoints=DATA/'retained'/arm
    receipt=HERE/(arm+'.json')
    if receipt.exists():
        return True
    if not progress.exists():
        return False
    history=json.loads(progress.read_bytes())
    if not history or history[-1]['global_step']!=STEP:
        return False
    # Both progress and resume are atomically replaced by the native writer. Read the
    # internal cursor before committing the link, including on a restart between files.
    checkpoints.mkdir(parents=True,exist_ok=True)
    target=checkpoints/f'global-{STEP}.pt'
    candidate=checkpoints/'candidate'
    if not target.exists():
        if not candidate.exists():
            os.link(DATA/arm/'resume.pt', candidate)
        path=candidate
    else:
        path=target
    import torch
    state=torch.load(path,weights_only=False,map_location='cpu',mmap=True)
    if state['updates']!=history:
        if path==candidate:
            candidate.unlink()
            return False
        raise ValueError('Saved checkpoint and atomic native receipt differ')
    assert state['arm']==arm and state['cursor']==56 and [u['global_step'] for u in state['updates']]==list(range(751,758))
    assert {int(v['step']) for v in state['optimizer']['state'].values()}=={STEP}
    assert all(k in state for k in ('model','optimizer','scheduler','scaler_enabled','rng','numpy_rng','py_rng','binding'))
    del state
    if path==candidate:
        candidate.replace(target)
    with target.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    doc=dict(arm=arm,global_step=STEP,examples=56,bytes=target.stat().st_size,sha256=digest,
             checkpoint=str(target),source_progress_sha256=hashlib.sha256(progress.read_bytes()).hexdigest())
    tmp=receipt.with_suffix('.pending')
    tmp.write_text(json.dumps(doc,indent=2)+'\n');tmp.replace(receipt)
    return True


def main():
    while True:
        states=[snapshot(a) for a in ('original','radial')]
        if all(states) or subprocess.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode:
            break
        time.sleep(25)


if __name__=='__main__':
    main()
