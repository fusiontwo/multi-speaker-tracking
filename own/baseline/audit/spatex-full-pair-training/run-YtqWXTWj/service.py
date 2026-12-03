"""Fair, cumulative-budget queue for one frozen experiment."""
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parent))
from shared import HERE,ART,GATE,HOLD,sha,read,put,dump
from report import publish

LOCKS=('large-gpu.lock','dicow-second-gpu.lock')
STAGES=['eval-85-gate','eval-85-validation','eval-initial-gate','eval-initial-validation',
        'train-standard','train-paired','eval-standard-gate','eval-paired-gate','eval-standard-validation','eval-paired-validation']
CAP=3000
SLICE=300


def utc():
    return datetime.now(timezone.utc).isoformat()


def event(path,row):
    with path.open('a') as f:
        print(json.dumps(dict(utc=utc(),**row)),file=f,flush=True)
        os.fsync(f.fileno())


def status(job,phase,**fields):
    obj=dict(utc=utc(),attempt=job.name,phase=phase,**fields)
    dump(HERE/'status.json',obj)
    event(job/'events.jsonl',obj)
    print(json.dumps(obj),flush=True)


def charged(job):
    p=job/'leases.jsonl'
    if not p.exists():
        return 0
    return sum(r['charged_seconds'] for line in p.read_text().splitlines() if (r:=json.loads(line))['event']=='released')


def probe():
    def query(kind,keys):
        return subprocess.check_output(['nvidia-smi','-i','0',f'--query-{kind}={keys}','--format=csv,noheader,nounits'],
                                       text=True,timeout=3).strip()
    uuid,total,free=query('gpu','uuid,memory.total,memory.free').split(', ')
    pids=[int(s) for s in query('compute-apps','pid').splitlines()]
    assert uuid.startswith('GPU-') and int(total)>0
    return dict(uuid=uuid,total_mib=int(total),free_mib=int(free),compute_pids=pids)


def admitted(g):
    return not g['compute_pids'] and g['free_mib']>=11264


def verify_frozen():
    subprocess.run(['sha256sum','--quiet','-c','frozen.sha256'],cwd=HERE,check=True)
    assert read(HERE/'cpu-readiness.json')['passed']


def stage_run(job,name,g,deadline,fds):
    stage=job/name
    stage.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=g['uuid'],PAIR_LEASE_FDS=','.join(map(str,fds)),
             PAIR_MEMORY_FRACTION=str(9216/g['total_mib']),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
             OPENBLAS_NUM_THREADS='1',PRA_NUM_THREADS='2',TORIO_USE_FFMPEG_VERSION='5',MPLBACKEND='Agg',
             CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLCONFIGDIR=str(HERE/'cache/mpl'),XDG_CACHE_HOME=str(HERE/'cache'),
             HF_HUB_OFFLINE='1',SPATEX_OFFICIAL_ROOT=str(ART/'src/spatex'))
    cmd=[str(ART/'env/spatex-train-gpu/bin/python'),'-IB',str(HERE/'worker.py'),job.name,name]
    with (stage/'worker.log').open('x') as f:
        proc=subprocess.Popen(cmd,pass_fds=tuple(fds),start_new_session=True,env=env,cwd=HERE,stdout=f,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                remaining=deadline-time.monotonic()
                if remaining<=10:
                    raise TimeoutError(f'{name}: bounded hold exhausted')
                try:
                    proc.wait(timeout=min(2,remaining-10))
                except subprocess.TimeoutExpired:
                    sample=probe()
                    assert sample['uuid']==g['uuid']
                    external=[]
                    for pid in sample['compute_pids']:
                        try:
                            if os.getpgid(pid)!=proc.pid:
                                external.append(pid)
                        except ProcessLookupError:
                            continue
                    event(stage/'samples.jsonl',dict(**sample,external=external))
                    if external:
                        raise RuntimeError(f'{name}: external compute client appeared; stopping only the audit')
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=5)
    if proc.returncode!=0:
        raise RuntimeError(f'{name}: worker exit {proc.returncode}; see {stage.relative_to(HERE)}/worker.log')
    assert read(stage/'done.json')['stage']==name


def close_lease(job):
    p=job/'in-flight.json'
    if not p.exists():
        return
    rec=read(p)
    # Use a stable stage/attempt id if the finalizer lands between append and unlink.
    prior=(job/'leases.jsonl').read_text().splitlines()
    if not any(r['event']=='released' and r['id']==rec['id'] for line in prior if (r:=json.loads(line))):
        rec['charged_seconds']=max(0,time.monotonic()-rec['monotonic_start'])
        event(job/'leases.jsonl',dict(event='released',**rec))
    p.unlink()


def queue(job):
    verify_frozen()
    for name in STAGES:
        while True:
            with ExitStack() as stack:
                fds=[]
                for lock in LOCKS:
                    status(job,'queued',stage=name,waiting_for=lock,gpu_seconds_used=charged(job))
                    f=stack.enter_context((ART/lock).open('rb'))
                    fcntl.flock(f,fcntl.LOCK_EX)
                    fds.append(f.fileno())
                started=time.monotonic()
                available=min(SLICE,CAP-charged(job))
                if available<=12:
                    raise TimeoutError('Cumulative GPU ceiling exhausted')
                rec=dict(stage=name,id=time.time_ns(),monotonic_start=started,reserved_seconds=available)
                event(job/'leases.jsonl',dict(event='acquired',**rec))
                dump(job/'in-flight.json',rec)
                try:
                    g=probe()
                    if admitted(g):
                        verify_frozen()
                        if shutil.disk_usage(HERE).free<32_000_000_000:
                            raise RuntimeError('Insufficient checkpoint headroom including resident project reserve')
                        status(job,'running',stage=name,gpu=g,gpu_seconds_used=charged(job))
                        stage_run(job,name,g,started+available,fds)
                        break
                finally:
                    close_lease(job)
            status(job,'queued',stage=name,waiting_for='idle GPU',gpu=g)
            time.sleep(30)
        if name!=STAGES[-1]:
            status(job,'yielded',completed_stage=name,gpu_seconds_used=charged(job))
            time.sleep(30)
    verify_frozen()
    assert sha(GATE/'gate3_state.pt')==HOLD
    publish(job)
    status(job,'complete',report='RESULT.md',gpu_seconds_used=charged(job))


def failed(job,why):
    close_lease(job)
    publish(job,error=why)
    status(job,'incomplete',reason=why,report='RESULT.md',gpu_seconds_used=charged(job))


if __name__=='__main__':
    action,basename=sys.argv[1:]
    job=HERE/basename
    assert job.parent==HERE and job.name.startswith('run-') and job.is_dir()
    if action=='serve':
        try:
            queue(job)
        except Exception as exc:
            put(job/'exception.txt',traceback.format_exc().encode())
            failed(job,str(exc) or repr(exc))
            raise
    elif action=='stop':
        s=read(HERE/'status.json') if (HERE/'status.json').exists() else {}
        if s.get('attempt')!=basename or s.get('phase') not in ('complete','incomplete'):
            failed(job,'User service terminated: '+str(os.environ.get('SERVICE_RESULT'))+' / '+str(os.environ.get('EXIT_STATUS')))
    else:
        raise ValueError(action)
