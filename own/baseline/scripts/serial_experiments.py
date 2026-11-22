"""Execute registered workloads in one bounded user cgroup, preserving native experiment receipts."""
import fcntl
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from datetime import datetime, timezone

LOG = Path('results/logs/serial_experiments')
CONFIG = Path('configs/serial_experiments.json')
GIB = 1024**3


def save(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    directory=os.open(path.parent,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def cgroup():
    relative = Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    return Path('/sys/fs/cgroup') / relative


def sample():
    mem = {k.split(':')[0]: int(k.split()[1])*1024 for k in Path('/proc/meminfo').read_text().splitlines()}
    result = {'time':time.time(), 'ram_free_gib':mem['MemAvailable']/GIB, 'swap_free_gib':mem['SwapFree']/GIB}
    for label, root in [('disk','.'),('shm','/dev/shm')]:
        space=os.statvfs(root)
        result[label+'_free_gib']=space.f_bavail*space.f_frsize/GIB
    cpus = [p for p in Path('/sys/class/hwmon').glob('*/temp1_input') if (p.parent/'name').read_text().strip()=='k10temp']
    if cpus:
        result['cpu_c']=float(cpus[0].read_text())/1000
    cmd=['nvidia-smi','--query-gpu=temperature.gpu,memory.free','--format=csv,noheader,nounits']
    try:
        reading=subprocess.check_output(cmd,timeout=4,text=True).strip().splitlines()[0]
        temperature,free=map(int,reading.split(','))
        result.update(gpu_c=temperature,gpu_free_gib=free/1024)
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        pass
    result['cgroup_gib']=int((cgroup()/'memory.current').read_text())/GIB
    return result


def reasons(s, starting, gpu):
    floors={'ram_free_gib':16 if starting else 10, 'disk_free_gib':3 if starting else 2.5,
            'shm_free_gib':5 if starting else 4, 'swap_free_gib':2 if starting else 1}
    if gpu:
        floors['gpu_free_gib']=9 if starting else .25
    unsafe=[name for name,v in floors.items() if s.get(name,0)<v]
    if s.get('cgroup_gib',0)>=21:
        unsafe.append('cgroup_gib')
    if s.get('cpu_c',0)>=93 or s.get('gpu_c',0)>=83:
        unsafe.append('temperature')
    return unsafe


def record(value):
    path=LOG/'telemetry.jsonl'
    if path.exists() and path.stat().st_size>8*1024**2:
        path.replace(path.with_suffix('.previous.jsonl'))
    with path.open('a') as f:
        print(json.dumps(value),file=f,flush=True)
        os.fsync(f.fileno())


def receipt(path):
    source=Path(path)
    if not source.is_file():
        return None
    raw=source.read_bytes()
    if source.suffix=='.json':
        parsed=json.loads(raw)
        if not isinstance(parsed,(list,dict)) or not parsed:
            raise ValueError('Empty native receipt '+str(path))
    return hashlib.sha256(raw).hexdigest()


def stop_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        deadline=time.monotonic()+12
        while time.monotonic()<deadline:
            proc.poll()
            try:
                os.killpg(proc.pid,0)
            except ProcessLookupError:
                break
            time.sleep(.1)
        else:
            os.killpg(proc.pid,signal.SIGKILL)
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        proc.wait()


def run(job, boot):
    log=LOG/(job['name']+'.log')
    with log.open('a') as stream:
        print(datetime.now(timezone.utc).isoformat(),job['argv'],file=stream,flush=True)
        proc=subprocess.Popen(job['argv'],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                              start_new_session=True,env={**os.environ,**job.get('env',{})})
        try:
            while proc.poll() is None:
                data=sample()
                unsafe=reasons(data,False,job.get('gpu',False))
                record(dict(stage=job['name'],boot=boot,pid=proc.pid,unsafe=unsafe,**data))
                if unsafe:
                    stop_group(proc)
                    return 'pressure',unsafe
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode:
                return 'failed',proc.returncode
            if not all(Path(p).is_file() for p in job['outputs']):
                return 'failed','missing_native_receipt'
            return 'complete',0
        finally:
            if proc.poll() is None:
                stop_group(proc)


def main():
    global CONFIG, LOG
    args=argparse.ArgumentParser()
    mode=args.add_mutually_exclusive_group()
    mode.add_argument('--source-archives',action='store_true')
    mode.add_argument('--near-field',action='store_true')
    options=args.parse_args()
    archives=options.source_archives
    near_field=options.near_field
    if archives:
        CONFIG=Path('configs/source_archives.json')
        LOG=Path('results/logs/source_archives')
    if near_field:
        CONFIG=Path('configs/near_field_renderer.json')
        LOG=Path('results/logs/near_field_renderer')
    LOG.mkdir(parents=True,exist_ok=True)
    guard=(LOG/'lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cap=(cgroup()/'memory.max').read_text().strip()
    if cap=='max' or int(cap)>(1 if archives else 6 if near_field else 24)*GIB:
        raise RuntimeError('Run through the corresponding bounded user service')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    statepath=LOG/'state.json'
    old=json.loads(statepath.read_text()) if statepath.is_file() else {}
    history=old.get('history',{})
    record(dict(event='supervisor_start',pid=os.getpid(),boot=boot,time=time.time(),
                supervisor_sha256=receipt(__file__),cgroup=str(cgroup()),memory_max_bytes=int(cap)))
    if old.get('status')=='running' and old.get('boot')==boot and not any(
        j['name']==old['stage'] and all(Path(p).is_file() for p in j['outputs'])
        for j in json.loads(CONFIG.read_text())
    ):
        name=old['stage']
        past=history.setdefault(name,{})
        past.update(outcome='interrupted_within_boot',attempts=past.get('attempts',0)+1,retry_after=time.time()+90)
    def status(phase,**more):
        save(statepath,dict(status=phase,boot=boot,updated=time.time(),history=history,**more))
    while True:
        jobs=json.loads(CONFIG.read_text())
        blocked=[]
        for job in jobs:
            if all(Path(x).is_file() for x in job['outputs']):
                existing={path:receipt(path) for path in job['outputs']}
                saved=history.get(job['name'],{}).get('evidence',{})
                if saved and saved!=existing:
                    raise ValueError('Completed artifact changed: '+job['name'])
                if not saved:
                    past=history.setdefault(job['name'],{})
                    past.update(outcome='complete',evidence=existing)
                continue
            if not all(Path(x).is_file() for x in job.get('needs',[])):
                blocked.append(job['name'])
                continue
            name=job['name']
            past=history.get(name,{})
            if past.get('attempts',0)>=3:
                blocked.append(name)
                continue
            if time.time()<past.get('retry_after',0):
                blocked.append(name)
                continue
            data=sample()
            unsafe=reasons(data,True,job.get('gpu',False))
            if unsafe:
                status('waiting_for_capacity',stage=name,reason=unsafe)
                record(dict(stage=name,unsafe=unsafe,**data))
                time.sleep(30)
                break
            status('running',stage=name,argv=job['argv'])
            outcome,detail=run(job,boot)
            count=past.get('attempts',0)+int(outcome=='failed')
            history[name]=dict(outcome=outcome,detail=detail,attempts=count,finished=time.time(),
                               retry_after=time.time()+90 if outcome!='complete' else 0)
            if outcome=='complete':
                history[name]['evidence']={p:receipt(p) for p in job['outputs']}
            status(outcome,stage=name)
            break
        else:
            if not blocked:
                status('completed_registered_queue')
                return
            status('waiting_for_inputs_or_retry',pending=blocked)
            time.sleep(60)


if __name__=='__main__':
    main()
