"""Queue, admit, and publish one bounded SPATEX CUDA verification independently of chat."""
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

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=ROOT/'.artifacts'
LOCKS=('large-gpu.lock','dicow-second-gpu.lock')
UNIT='spatex-fixed4-cuda-resume-audit.service'


def now():
    return datetime.now(timezone.utc).isoformat()


def put(path,data):
    tmp=path.with_suffix('.pending')
    tmp.write_text(data)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def state(folder,phase,**info):
    row=dict(utc=now(),phase=phase,attempt=folder.name,**info)
    with (folder/'events.jsonl').open('a') as f:
        print(json.dumps(row),file=f)
    put(HERE/'status.json',json.dumps(row,indent=2)+'\n')
    print(phase,info,flush=True)


def probe():
    def query(kind,fields):
        return subprocess.check_output(['nvidia-smi','-i','0',f'--query-{kind}={fields}','--format=csv,noheader,nounits'],
                                       text=True,timeout=8).strip()
    uuid,name,total,free=[s.strip() for s in query('gpu','uuid,name,memory.total,memory.free').split(',')]
    pids=[int(x) for x in query('compute-apps','pid').splitlines() if x.strip()]
    if not uuid.startswith('GPU-') or int(total)<=0:
        raise ValueError('Invalid GPU identity')
    return dict(uuid=uuid,name=name,total_mib=int(total),free_mib=int(free),compute_pids=pids)


def idle(gpu):
    return not gpu['compute_pids'] and gpu['free_mib']>=8192


def publish(folder,reason=None):
    path=folder/'result.json'
    r=read(path) if path.exists() else None
    ok=bool(not reason and r and r['passed'] and r['production_cuda_amp'])
    lines=['# SPATEX CUDA fixed-4 mid-epoch verification','',
           '**'+('Passed' if ok else 'Failed')+'** at '+now()+'.','']
    if reason:
        lines.append(reason+'\n')
    if r:
        lines += [f"Device {r['device']}. Elapsed {r['elapsed_seconds']:.1f} seconds. "
                  "The fixed-4 trainer used FP16 autocast and its own CUDA GradScaler.",'',
                  '| Arm | Processed forwards | Replayed uncommitted microbatches | State comparison |',
                  '|---|---:|---:|---|']
        for name,arm in r['arms'].items():
            lines.append(f"| {name} | {len(arm['trace_ref_indices'])} | {int(name=='mid')} | "
                         f"{'exact' if arm['passed'] else 'difference recorded'} |")
        lines+=['','The fixture covers two reduced epochs with one prefetch worker, 5 training and 2 validation '
                'batches per epoch and 6 optimizer updates per completed arm. The comparison includes numbered model, '
                'Adam, scheduler, scaler and metric states, boundary RNG and loader generator state, validation and batch order.','',
                f"[Full comparisons]({folder.name}/result.json)"]
    else:
        lines += ['The run ended before the complete comparison was available. Inspect the last trainer log and launcher receipts.','']
    lines += ['',f"[Attempt records]({folder.name}/) · [Preregistration](PREREG.md) · [CPU preflight](cpu-001/result.json)"]
    put(HERE/'RESULT.md','\n'.join(lines)+'\n')
    state(folder,'passed' if ok else 'failed',reason=reason,report='RESULT.md')
    return ok


def work(folder,gpu):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],SPATEX_MEM_FRACTION=str(6144/gpu['total_mib']),
             MPLCONFIGDIR=str(folder/'mpl'),XDG_CACHE_HOME=str(folder/'cache'),HF_HUB_OFFLINE='1')
    cmd=[str(ART/'env/spatex-train-gpu/bin/python'),'-IB',str(HERE/'check.py'),'cuda',str(folder)]
    with (folder/'driver.log').open('x') as log:
        proc=subprocess.Popen(cmd,env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+705
            while True:
                try:
                    rc=proc.wait(timeout=min(3,max(0.01,deadline-time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic()>=deadline:
                        raise TimeoutError('GPU verification exceeded its 705-second limit')
                sample=probe()
                if sample['uuid']!=gpu['uuid']:
                    raise RuntimeError('Admitted GPU identity changed')
                external=[]
                for pid in sample['compute_pids']:
                    try:
                        if os.getpgid(pid)!=proc.pid:
                            external.append(pid)
                    except ProcessLookupError:
                        continue
                with (folder/'gpu-samples.jsonl').open('a') as f:
                    print(json.dumps(dict(utc=now(),**sample,external=external)),file=f)
                if external:
                    raise RuntimeError(f'New external GPU compute client detected: {external}; stopping audit workers')
        finally:
            # Includes orphaned prefetch children of the two deliberately killed trainers.
            try:
                os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
            else:
                time.sleep(1)
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()
    if rc:
        raise RuntimeError(f'CUDA driver exited {rc}. See {folder.name}/driver.log and per-process logs.')


def release_check():
    subprocess.run(['sha256sum','--quiet','-c','frozen.sha256'],cwd=HERE,check=True)
    cpu=read(HERE/'cpu-001/result.json')
    assert cpu['device']=='cpu' and cpu['passed'] and not cpu['production_cuda_amp']


def serve(folder):
    try:
        release_check()
        while True:
            with ExitStack() as stack:
                for name in LOCKS:
                    state(folder,'queued',waiting_for=name)
                    lock=stack.enter_context((ART/name).open('rb'))
                    fcntl.flock(lock,fcntl.LOCK_EX)
                gpu=probe()
                if idle(gpu):
                    release_check()
                    free=shutil.disk_usage(HERE).free
                    if free<32_000_000_000:
                        raise RuntimeError(f'Insufficient disk headroom ({free} bytes)')
                    state(folder,'running',gpu=gpu,locks=list(LOCKS),disk_free_bytes=free,deadline_seconds=705)
                    start=time.monotonic()
                    work(folder,gpu)
                    put(folder/'lease.json',json.dumps(dict(gpu=gpu,locks=list(LOCKS),
                                                           seconds=time.monotonic()-start),indent=2)+'\n')
                    break
            state(folder,'queued',waiting_for='idle GPU after both locks',gpu=gpu)
            time.sleep(20)
        return publish(folder)
    except Exception as exc:
        put(folder/'exception.txt',traceback.format_exc())
        publish(folder,str(exc))
        return False


def finalize(folder):
    # ExecStopPost runs even if systemd kills the launcher or its cgroup hits a resource limit.
    status=read(HERE/'status.json') if (HERE/'status.json').exists() else {}
    if status.get('attempt')==folder.name and status.get('phase') in ('passed','failed'):
        return
    publish(folder,'Service terminated before the verifier could publish. systemd result '+
            str(os.environ.get('SERVICE_RESULT'))+', exit status '+str(os.environ.get('EXIT_STATUS'))+'.')


if __name__=='__main__':
    action,name=sys.argv[1:]
    folder=HERE/name
    assert folder.parent==HERE and folder.name.startswith('gpu-') and folder.is_dir()
    if action=='stop':
        finalize(folder)
    elif action=='serve':
        sys.exit(0 if serve(folder) else 1)
    else:
        raise ValueError(action)
