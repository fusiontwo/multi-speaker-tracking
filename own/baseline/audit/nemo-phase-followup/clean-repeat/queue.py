"""One serial GPU queue. A blocked admission consumes neither GPU lock."""
import csv
import fcntl
import os
from contextlib import ExitStack
from datetime import datetime, timezone, timedelta
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from study import HERE, BASE, ROOT, STACKS, now, load, dump, sha, freeze, original

GIB=2**30
LIMIT=1200
DISK=31_000_000_000+2_000_000_000+LIMIT*1_024_000
GROUP=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')

def state(stage,side=None,**fields):
    info=dict(utc=now(),stage=stage,side=side,pid=os.getpid(),**fields)
    dump(HERE/'status.json',info)
    with (HERE/'events.jsonl').open('a') as f: f.write(__import__('json').dumps(info)+'\n')

def memory():
    return int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')).split()[1])*1024

def budget():
    return dict(free_bytes=shutil.disk_usage(HERE).free,required_bytes=DISK,capture_reserve_bytes=31_000_000_000,
                concurrent_capture_bytes=LIMIT*1_024_000,output_and_scratch_bytes=2_000_000_000,
                available_ram_bytes=memory(),admission_ram_bytes=22*GIB,cgroup_limit_bytes=(GROUP/'memory.max').read_text().strip())

def lock_and_gate(ctx):
    b=budget()
    if b['cgroup_limit_bytes']!=str(12*GIB):raise RuntimeError('unexpected cgroup limit')
    if b['free_bytes']<DISK or b['available_ram_bytes']<22*GIB: return 'disk or host memory',b
    for name in ('large-gpu.lock','dicow-second-gpu.lock'):
        f=ctx.enter_context((ROOT/name).open('rb'))
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 'busy '+name,b
    def query(kind,fields):
        return subprocess.check_output(['nvidia-smi','-i','0',f'--query-{kind}={fields}','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
    free=query('gpu','memory.free')
    pids=query('compute-apps','pid')
    b.update(vram_free_mib=int(free),compute_pids=pids.splitlines())
    if pids or int(free)<8192: return 'GPU in use or insufficient VRAM',b
    return None,b

def env_for(folder,cpu=False):
    env=dict(os.environ)
    for k in ('PYTHONPATH','PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','NEMO_MANAGED_ALLOC','NEMO_HOOK_MAIN','NEMOTRON_LEAN','NEMOTRON_LEAN_SPY',
              'NEMO_MEMORY_STATS','PL_GLOBAL_SEED','PL_SEED_WORKERS'):
        env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES='' if cpu else '0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for key in ('TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','HF_HOME','TORCH_HOME','NEMO_CACHE_DIR'):
        path=folder/'scratch'/key
        path.mkdir(parents=True,exist_ok=True)
        env[key]=str(path)
    return env

def run(args,folder,log,env,seconds):
    start=time.monotonic()
    with (folder/log).open('x') as f:
        child=subprocess.Popen(args,cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while child.poll() is None:
                if time.monotonic()-start>seconds:raise TimeoutError(f'{log} exceeded {seconds}s')
                if shutil.disk_usage(HERE).free<31_000_000_000:raise RuntimeError('capture reserve reached')
                time.sleep(2)
            if child.returncode:raise RuntimeError(f'{log} exit {child.returncode}')
        except BaseException:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait()
            raise
    return time.monotonic()-start

def decode(side,reg,b):
    src=original(side);folder=HERE/(side+'-repeat')
    assert freeze(side)==reg['inputs'][side]
    folder.mkdir()
    shutil.copyfile(src/'audio.jsonl',folder/'audio.jsonl')
    argv=load(src/'command.json')
    paths=dict(out_rttm_dir=folder/'rttm',out_preds_tensors=folder/'predictions.pt')
    argv=[str(k)+'='+str(paths[k]) if (k:=arg.partition('=')[0]) in paths else arg for arg in argv]
    assert 'max_batch_dur=3000.0' in argv and not (folder/'predictions.pt').exists()
    dump(folder/'command.json',argv)
    state('inference',side,admission=b,deadline_seconds=LIMIT)
    elapsed=run(argv,folder,'inference.log',env_for(folder),LIMIT)
    log=(folder/'inference.log').read_text()
    assert 'Seed set to 42' in log and log.count('No saved prediction tensors found.')==1 and 'Inference profile:' in log
    expected={row['uid'] for row in reg['inputs'][side]['rows']}
    assert {p.stem for p in (folder/'rttm').glob('*.rttm')}==expected and (folder/'predictions.pt').stat().st_size>0
    dump(folder/'decoded.json',dict(utc=now(),elapsed_s=elapsed,admission=b,command_sha256=sha(folder/'command.json')))

def cpu_score(side):
    folder=HERE/(side+'-repeat');python=load(folder/'command.json')[0]
    env=env_for(folder,cpu=True)
    state('cpu_scoring',side)
    run([python,'-B',str(BASE/'recipes/nemo_score.py'),str(folder)],folder,'score.log',env,300)
    score=load(folder/'score.json')
    assert score['recordings']==16
    dump(folder/'complete.json',dict(utc=now(),score=score,cgroup_peak_bytes=int((GROUP/'memory.peak').read_text())))
    # Use the same comparison interpreter for all comparisons, including historical scores.
    run([load(original('A')/'command.json')[0],'-B',str(HERE/'analyse.py')],folder,'analysis.log',env,300)

def main():
    reg=load(HERE/'registration.json')
    assert sha(HERE/'preregister.md')==reg['prereg_sha256']
    deadline=time.monotonic()+24*3600
    failed={}
    for side in reg['order']:
        try:
            while True:
                if time.monotonic()>deadline:raise TimeoutError('24-hour admission window elapsed')
                with ExitStack() as locks:
                    wait,b=lock_and_gate(locks)
                    if wait is None:
                        decode(side,reg,b)
                        break
                state('waiting',side,reason=wait,preflight=b,poll_seconds=30)
                time.sleep(30)
            cpu_score(side)
        except Exception:
            failed[side]=traceback.format_exc()
            state('attempt_failed',side,error=failed[side])
    state('partial' if failed else 'complete',errors=failed)
    return bool(failed)

if __name__=='__main__':
    try:sys.exit(main())
    except Exception:
        state('failed',error=traceback.format_exc());raise
