"""Low-priority, dependency-gated diagnostic with isolated terminal publication."""
import fcntl
import json
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from local import *
import service as leases
from outcome import publish

# Use the already validated parent stage supervisor, scoped to this experiment.
leases.HERE=BASE
UNIT='dicow-direct-20261203.service'
DICOW=ART/'outputs/dicow-direct-20261203'
BOUND='batch-nsh5zmsc'
STAGES=('train-corrected','eval-release85-heldout','eval-paired-heldout','eval-corrected-heldout','eval-corrected-gate')
CAP=600
SLICE=120

def dependencies(pair_state,comparison_exists,producer_state,summaries):
    if pair_state=='incomplete':
        raise RuntimeError('Original paired experiment ended incomplete; prerequisite comparison unavailable')
    waiting=[]
    keys={f'{s}/{k}/{side}' for s in ('libri3-both','nsf') for k in ('segments','oracle','diar') for side in ('a','b')}
    terminal={'completed','reused','failed','blocked_driver','deferred'}
    complete=any(set(s)==keys and set(s.values())<=terminal for s in summaries)
    if not complete or producer_state not in ('inactive','failed'):
        waiting.append('DiCoW P0')
    if pair_state!='complete' or not comparison_exists:
        waiting.append('original paired test')
    return waiting

def pending():
    # A retry can satisfy P0, but an older unrelated ledger cannot release this queue.
    bound=DICOW/BOUND
    first=(bound/'plan.json').stat().st_mtime_ns
    ledgers=[q for q in DICOW.glob('batch-*/summary.json') if (q.parent/'plan.json').stat().st_mtime_ns>=first]
    states=[read(p)['statuses'] for p in ledgers]
    state=subprocess.check_output(['systemctl','--user','show',UNIT,'-p','ActiveState','--value'],text=True,timeout=10).strip()
    pair=read(PARENT/'status.json')
    assert pair['attempt']==ORIG.name
    return dependencies(pair['phase'],(ORIG/'comparison.json').is_file(),state,states)

def verify_frozen():
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=BASE,check=True)
    subprocess.run(['sha256sum','--quiet','-c','frozen.sha256'],cwd=PARENT,check=True)
    assert sha(ORIG/'train-paired/done.json')==read(BASE/'preflight.json')['original_paired_receipt']

def serve(run):
    verify_frozen()
    for stage in STAGES:
        prior=None
        while True:
            waiting=pending()
            if waiting:
                if prior!=waiting:
                    leases.status(run,'queued',stage=stage,waiting_for=waiting,charged_seconds=leases.charged(run))
                prior=waiting
                time.sleep(30)
                continue
            prior=None
            with ExitStack() as stack:
                handles=[]
                for name in leases.LOCKS:
                    leases.status(run,'queued',stage=stage,waiting_for=name,charged_seconds=leases.charged(run))
                    f=stack.enter_context((ART/name).open('rb'))
                    fcntl.flock(f,fcntl.LOCK_EX)
                    handles.append(f.fileno())
                if not pending():
                    start=time.monotonic()
                    remain=min(SLICE,CAP-leases.charged(run))
                    if remain<=12:
                        raise TimeoutError('Total lease ceiling reached')
                    rec=dict(stage=stage,id=time.time_ns(),monotonic_start=start,reserved_seconds=remain)
                    leases.event(run/'leases.jsonl',dict(event='acquired',**rec))
                    dump(run/'in-flight.json',rec)
                    try:
                        g=leases.probe()
                        if leases.admitted(g):
                            verify_frozen()
                            if shutil.disk_usage(BASE).free<42_150_000_000:
                                raise RuntimeError('Insufficient disk reserve for the project and diagnostic output')
                            leases.status(run,'running',stage=stage,gpu=g)
                            leases.stage_run(run,stage,g,start+remain,handles)
                            break
                    finally:
                        leases.close_lease(run)
            leases.status(run,'queued',stage=stage,waiting_for='idle device and dependencies')
            time.sleep(30)
        if stage!=STAGES[-1]:
            leases.status(run,'yielded',completed=stage,charged_seconds=leases.charged(run))
            time.sleep(30)
    verify_frozen()
    publish(run)
    leases.status(run,'complete',report='RESULT.md',charged_seconds=leases.charged(run))

def fail(run,why):
    leases.close_lease(run)
    publish(run,error=why)
    leases.status(run,'incomplete',reason=why,charged_seconds=leases.charged(run))

if __name__=='__main__':
    action,basename=sys.argv[1:]
    run=BASE/basename
    assert run.parent==BASE and basename.startswith('run-') and run.is_dir()
    if action=='serve':
        try:
            serve(run)
        except Exception as exc:
            put(run/'exception.txt',traceback.format_exc().encode())
            fail(run,repr(exc))
            raise
    elif action=='stop':
        s=read(BASE/'status.json') if (BASE/'status.json').is_file() else {}
        if s.get('attempt')!=basename or s.get('phase') not in ('complete','incomplete'):
            fail(run,'Service stopped with '+str(os.environ.get('SERVICE_RESULT')))
    else:
        raise ValueError(action)
