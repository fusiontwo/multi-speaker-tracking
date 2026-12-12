"""Supervise one baseline worker at a time after the unclean restart."""
from contextlib import contextmanager, nullcontext
import hashlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OUT=(ROOT/'.artifacts/outputs/dicow-nsf-b-token-recovery').resolve()
EVENTS=HERE/'boot-guard-events.jsonl'
GIB=2**30
UNIT='dicow-nsf-b-bounded-1204.service'
BOOT=Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def event(kind,**details):
    row=dict(time=time.time(),boot=BOOT,event=kind,**details)
    with EVENTS.open('a') as f:
        f.write(json.dumps(row)+'\n')
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(row),flush=True)


def host():
    v={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','SwapTotal:','SwapFree:'))}
    psi={s.split()[0]:float(s.split()[1].split('=')[1]) for s in Path('/proc/pressure/memory').read_text().splitlines()}
    fs=os.statvfs(OUT)
    return dict(available=v['MemAvailable'],swap_used=v['SwapTotal']-v['SwapFree'],full_psi10=psi['full'],disk_free=fs.f_bavail*fs.f_frsize)


def allow(h):
    return h['available']>=36*GIB and h['full_psi10']<0.1 and h['disk_free']>=43_500_000_000


def danger(h):
    return h['available']<=24*GIB or h['full_psi10']>=0.5 or h['disk_free']<=42_600_000_000


def foreign_cuda(owner=''):
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                                    text=True,stderr=subprocess.DEVNULL,timeout=3)
    except (subprocess.SubprocessError,OSError):
        return ['telemetry-unavailable']
    foreign=[]
    for item in raw.split():
        if not item.isdecimal():
            return ['unknown-client']
        try:
            group=Path('/proc',item,'cgroup').read_text().strip().split('::',1)[1]
        except FileNotFoundError:
            continue
        except (IndexError,PermissionError):
            group=''
        if not owner or not (group==owner or group.startswith(owner+'/')):
            foreign.append(int(item))
    return foreign


def props():
    cmd=['systemctl','--user','show',UNIT,'-p','ActiveState','-p','Result','-p','MemoryCurrent','-p','ControlGroup']
    out=subprocess.run(cmd,capture_output=True,text=True,check=False).stdout
    return dict(s.split('=',1) for s in out.splitlines() if '=' in s)


def cached():
    return len(list((OUT/'tokens').glob('[0-9]*.json')))


def sync_path(path):
    fd=os.open(path,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def origin_rows(trace):
    # Every native append ends in a newline. Preserve any incomplete final bytes for inspection.
    return [json.loads(line) for line in trace.read_bytes().split(b'\n')[:-1]]


def sync_new_batches(folder,start):
    """Flush only fully attested new native records. A decoder may still be appending its final line."""
    cache=folder/'tokens'
    origins={}
    end=start
    while (meta:=cache/f'{end:05d}.json').is_file():
        contents=meta.read_bytes()
        data=json.loads(contents)
        assert data['request']['index']==end
        work=Path(data['raw_run'])
        assert work.parent==folder and work.name.startswith('decode-')
        trace=work/'batch-origins.jsonl'
        if work not in origins:
            if not trace.is_file():
                break
            origins[work]={row['batch']:row for row in origin_rows(trace) if row['mode']=='raw'}
        row=origins[work].get(end)
        if row is None:
            break
        assert row['source']==str(work) and row['receipt_sha256']==hashlib.sha256(contents).hexdigest()
        payload=meta.with_suffix('.npz')
        with payload.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==data['sha256']
            os.fsync(f.fileno())
        sync_path(meta)
        end+=1
    if end>start:
        sync_path(cache)
        for work in origins:
            sync_path(work/'batch-origins.jsonl')
            sync_path(work)
        sync_path(folder)
    return end


def checked_batches(folder=OUT, recover_tail=False):
    cache=folder/'tokens'
    raw={}
    for trace in folder.glob('decode-*/batch-origins.jsonl'):
        for row in origin_rows(trace):
            if row['mode']=='raw':
                assert row['batch'] not in raw and row['source']==str(trace.parent)
                raw[row['batch']]=(row['source'],row['receipt_sha256'])
    assert sorted(raw)==list(range(len(raw))) and len(raw)<=389
    metas=sorted(cache.glob('[0-9]*.json'))
    for n in range(len(raw)):
        path=cache/f'{n:05d}.json'
        content=path.read_bytes()
        meta=json.loads(content)
        assert n==meta['request']['index']==int(path.stem)
        assert raw[n]==(meta['raw_run'],hashlib.sha256(content).hexdigest())
        assert hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest()==meta['sha256']
    prefix=len(raw)
    files=[*metas,*cache.glob('[0-9]*.npz')]
    assert all(p.stem==f'{int(p.stem):05d}' for p in files)
    extras=[p for p in files if int(p.stem)>=prefix]
    if extras:
        assert recover_tail and prefix<389 and all(p.stem==f'{prefix:05d}' for p in extras)
        # No raw-origin receipt exists for this single interrupted next batch. Retain its files before retry.
        archive=cache/'uncommitted'
        archive.mkdir(exist_ok=True)
        for path in extras:
            checksum=hashlib.sha256(path.read_bytes()).hexdigest()
            backup=archive/(checksum+'-'+path.name)
            if backup.exists():
                assert hashlib.sha256(backup.read_bytes()).hexdigest()==checksum
            else:
                os.link(path,backup)
            sync_path(backup)
            sync_path(archive)
            sync_path(cache)
            path.unlink()
        sync_path(cache)
    return prefix


def prepare_cache():
    cache=OUT/'tokens'
    cache.mkdir(exist_ok=True)
    with (cache/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return checked_batches(OUT,recover_tail=True)


RESOURCE_DIR=HERE.parent.parent/'resources'


@contextmanager
def exclusive(path):
    with path.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield


def start_admitted(argv,name,max_ram,high_ram):
    def ready(state):
        return allow(state) and (name!='decode' or not foreign_cuda())
    while True:
        if not ready(host()):
            time.sleep(1)
            continue
        with exclusive(RESOURCE_DIR/'admission.lock'):
            since=time.monotonic()
            h=host()
            while ready(h) and time.monotonic()-since<20:
                time.sleep(1)
                h=host()
            if not ready(h) or time.monotonic()-since<20:
                continue
            start=prepare_cache() if name=='decode' else cached()
            durable=sync_new_batches(OUT,0) if name=='decode' else start
            assert durable==start
            h=host()
            if not ready(h):
                continue
            # Refuse to adopt another launcher or kill an unrelated process.
            assert props().get('ActiveState') not in ('active','activating','deactivating')
            subprocess.run(['systemd-run','--user','--unit='+UNIT,'--working-directory='+str(ROOT),
                '-p','BindsTo=dicow-nsf-b-boot-guard-1204.service','-p','After=dicow-nsf-b-boot-guard-1204.service',
                '-p','Type=exec','-p','RemainAfterExit=yes','-p','KillMode=control-group','-p','TimeoutStopSec=4',
                '-p','MemoryHigh='+high_ram,'-p','MemoryMax='+max_ram,'-p','MemorySwapMax=0','-p','OOMPolicy=continue',
                '-p','Nice=12','-p','CPUWeight=20','-p','IOWeight=20',*argv],check=True)
            return start,durable,h


def launch(argv,name,max_ram,high_ram,soft_stop):
    lease=exclusive(RESOURCE_DIR/'active-gpu.lock') if name=='decode' else nullcontext()
    with lease:
        supervise(argv,name,max_ram,high_ram,soft_stop)


def supervise(argv,name,max_ram,high_ram,soft_stop):
    previous=None
    interruptions=0
    while True:
        start,durable,h=start_admitted(argv,name,max_ram,high_ram)
        event('worker-start',phase=name,batches=start,limits=[high_ram,max_ram],host=h)
        try:
            while True:
                h=host()
                state=props()
                group=state.get('ControlGroup','')
                memory=int(state['MemoryCurrent']) if state.get('MemoryCurrent','').isdigit() else 0
                other=foreign_cuda(group) if name=='decode' else []
                if danger(h) or memory>soft_stop or other:
                    event('early-stop',phase=name,batches=cached(),durable_batches=durable,host=h,cgroup_bytes=memory,foreign_cuda=other)
                    break
                if state.get('ActiveState')=='failed':
                    raise RuntimeError('worker failed: '+str(state))
                if state.get('ActiveState')=='inactive':
                    raise RuntimeError('worker disappeared: '+str(state))
                if name=='decode':
                    durable=sync_new_batches(OUT,durable)
                procs=Path('/sys/fs/cgroup')/group.lstrip('/')/'cgroup.procs'
                if group and procs.exists() and not procs.read_text().strip():
                    assert state.get('Result')=='success'
                    assert name!='decode' or durable==cached()
                    event('worker-finished',phase=name,batches=cached(),durable_batches=durable,host=h)
                    return
                # RemainAfterExit may have an empty ControlGroup after a clean exit.
                sub=subprocess.check_output(['systemctl','--user','show',UNIT,'-p','SubState','--value'],text=True).strip()
                if sub=='exited':
                    assert state.get('Result')=='success'
                    assert name!='decode' or durable==cached()
                    event('worker-finished',phase=name,batches=cached(),durable_batches=durable,host=h)
                    return
                time.sleep(1)
        finally:
            subprocess.run(['systemctl','--user','stop',UNIT],check=False)
            if name=='decode':
                event('stopped-prefix',durable_batches=sync_new_batches(OUT,durable),observed_batches=cached())
        current=cached()
        interruptions+=1
        if previous==current or interruptions>=3:
            raise RuntimeError('resource limit repeated; retained verified batches')
        previous=current
        time.sleep(30)


def main():
    event('guard-start',cached=prepare_cache(),host=host())
    if not (OUT/'completed.json').is_file():
        launch(['/usr/bin/python3','-IB',str(HERE/'recover.py')],'decode','12G','9G',10*GIB)
        assert (OUT/'completed.json').is_file()
    if not (HERE.parent/'nsf-complete.json').exists():
        launch(['/usr/bin/taskset','-c','9','/usr/bin/env','NUMBA_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                'OMP_NUM_THREADS=1',str(ROOT/'.artifacts/env/dicow-independent/bin/python'),'-IB',str(HERE/'audit.py')],
               'scorer','3G','2400M',2700*2**20)
        assert (HERE.parent/'nsf-complete.json').is_file()
    event('guard-complete',host=host())


if __name__=='__main__':
    main()
