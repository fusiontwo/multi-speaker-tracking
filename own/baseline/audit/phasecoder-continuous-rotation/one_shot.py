"""Queue one gate3d arm. The outer process owns both leases through worker and telemetry exit."""
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
ART = BASE / '.artifacts'
RECIPE = BASE / 'recipes/phasecoder_1p5m_gates_20261202.py'
ARM = dict(name='continuous-circle-48k', geom='continuous_rotation', arch='SMALL', seed=0,
           steps=48000, layout='repeat', lr=1e-4, w=[1.,1.,.5], mpe_scale=1.)
FIELDS = 'index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw'


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def status(**fields):
    path = OUT/'status.json'
    doc = json.loads(path.read_text()) if path.exists() else {}
    doc.update(fields, updated=stamp())
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, indent=2)+'\n')
    tmp.replace(path)


def query(kind, fields):
    output = subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'],
                                     timeout=5, text=True)
    return list(csv.reader(output.strip().splitlines(), skipinitialspace=True))


def mem_kib():
    return int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])


def hold():
    t0 = time.monotonic()
    # Both the already-running original waiter and the successor start a fresh hold
    # process here. Entering preflight consumes the single attempt, even on failure.
    with (OUT/'attempt-claim.json').open('x') as fp:
        json.dump(dict(at=stamp(), pid=os.getpid()), fp)
        fp.flush()
        os.fsync(fp.fileno())
    cpu = json.loads((OUT/'cpu-equivalence.json').read_text())
    assert cpu['passed'] and cpu['recipe_sha256'] == hashlib.sha256(RECIPE.read_bytes()).hexdigest()
    assert cpu['protocol_sha256'] == hashlib.sha256((OUT/'PROTOCOL.md').read_bytes()).hexdigest()
    if any((OUT/n).exists() for n in ['train.log','result.json','final-params.npz','predictions.npz']):
        raise FileExistsError('Prior launch or output in one-shot directory')
    disk = subprocess.run([sys.executable,'-B',str(BASE/'tools/training_disk_preflight.py'),str(OUT),
                           '--data','0','--checkpoints','16000000','--temporary','80000000',
                           '--reserve','31000000000','--capture-seconds','1200'], text=True, capture_output=True)
    gpu, apps = query('gpu',FIELDS), query('compute-apps','pid,used_gpu_memory')
    host_mem = mem_kib()
    preflight = dict(at=stamp(), disk=json.loads(disk.stdout), gpu=gpu, compute_apps=apps,
                     gpu_columns=FIELDS.split(','), mem_available_kib=host_mem, arm=ARM)
    (OUT/'preflight.json').write_text(json.dumps(preflight,indent=2)+'\n')
    if disk.returncode or apps or len(gpu)!=1 or int(gpu[0][4])<4000 or host_mem<11*1024**2:
        raise RuntimeError('Locked preflight did not pass')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_MEM_FRACTION='0.16',
               XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0', P15_3D_C='4',
               P15_CONTINUOUS_DIR=str(OUT))
    cmd = ['taskset','-c','4-7','nice','-n','10',str(ART/'env/phasecoder-gpu/bin/python'),'-IB',
           str(RECIPE),'gate3d',json.dumps([ARM])]
    with (OUT/'train.log').open('x') as log, (OUT/'telemetry.csv').open('x',newline='') as telemetry:
        proc = subprocess.Popen(cmd,env=env,cwd=BASE,stdout=log,stderr=subprocess.STDOUT)
        status(state='running', started=stamp(), pid=proc.pid, cpu_affinity='4-7', xla_fraction=.16)
        w = csv.writer(telemetry)
        w.writerow(['at','lease_seconds','used_mib','free_mib','util_pct','temp_c','power_w',
                    'process_gpu_mib','rss_kib','peak_rss_kib','host_available_kib','disk_free_bytes'])
        try:
            while proc.poll() is None:
                _,_,_,used,free,util,temp,power = query('gpu',FIELDS)[0]
                processes = dict(query('compute-apps','pid,used_gpu_memory'))
                try:
                    stat = (Path('/proc')/str(proc.pid)/'status').read_text().splitlines()
                except FileNotFoundError:
                    stat = []
                sizes = {s.split(':')[0]:s.split()[1] for s in stat if s.startswith(('VmRSS:', 'VmHWM:'))}
                w.writerow([stamp(),round(time.monotonic()-t0,2),used,free,util,temp,power,processes.get(str(proc.pid),''),
                            sizes.get('VmRSS',''),sizes.get('VmHWM',''),mem_kib(),shutil.disk_usage(OUT).free])
                telemetry.flush()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if proc.returncode:
            raise RuntimeError(f'Gate3d worker exited with status {proc.returncode}')
    r = json.loads((OUT/'result.json').read_text())
    assert r['complete'] and r['step']==48000 and r['backend']=='gpu'


def dispatch(queued_seconds):
    acquired = time.monotonic()
    status(state='preflight', acquired=stamp(), queue_seconds=round(queued_seconds,2))
    # One process group includes the preflight, worker and telemetry. Bound the entire hold.
    result = subprocess.run(['timeout','--kill-after=2s','1196s',sys.executable,'-IB',__file__,'hold'])
    status(state='complete' if result.returncode==0 else 'stopped', finished=stamp(),
           exit_code=result.returncode, lease_seconds=round(time.monotonic()-acquired,2))
    return result.returncode


def queue():
    start = time.monotonic()
    # A permanent marker acquired with O_EXCL prevents overlapping or repeated launches.
    (OUT/'queued-at.txt').open('x').close()
    (OUT/'queued-at.txt').write_text(stamp()+'\n')
    status(state='queued', queued=stamp(), queue_timeout_seconds=3600, lease_cap_seconds=1200)
    with (ART/'large-gpu.lock').open('r') as first, (ART/'dicow-second-gpu.lock').open('r') as second:
        while time.monotonic()-start < 3600:
            try:
                fcntl.flock(first,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fcntl.flock(second,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                fcntl.flock(first,fcntl.LOCK_UN)
                time.sleep(2)
                continue
            return dispatch(time.monotonic()-start)
    status(state='queue_expired')
    return 1


def follow_after_timeout():
    """Park without a GPU lease. Only a documented queue-only timeout permits takeover."""
    with (OUT/'followup.lock').open('a') as singleton:
        try:
            fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        while True:
            doc = json.loads((OUT/'status.json').read_text())
            state = doc['state']
            if state == 'complete':
                return 0
            if state == 'stopped':
                return doc.get('exit_code') or 1
            if state in ('queue_expired', 'queued_after_lock_timeout'):
                break
            if state not in ('queued', 'preflight', 'running'):
                raise RuntimeError(f'Unknown original waiter state {state!r}')
            time.sleep(10)
        markers = ('attempt-claim.json','preflight.json','train.log','result.json','predictions.npz','final-params.npz')
        if any((OUT/name).exists() for name in markers) or 'acquired' in doc or 'started' in doc:
            raise RuntimeError('Refusing takeover of a run that entered a lease or preflight')
        evidence = OUT/'original-lock-timeout.json'
        if state == 'queue_expired':
            if not evidence.exists():
                with evidence.open('x') as fp:
                    json.dump(doc, fp, indent=2)
            status(state='queued_after_lock_timeout', original_timeout_at=doc['updated'],
                   successor_started=stamp(), successor_pid=os.getpid())
        if json.loads(evidence.read_text())['state'] != 'queue_expired':
            raise RuntimeError('Missing original queue timeout evidence')

        # Join the kernel wait queue for the primary lease. Release it immediately if a
        # separate secondary-lease holder is still active. There is no deadline on waiting.
        with (ART/'large-gpu.lock').open('r') as first, (ART/'dicow-second-gpu.lock').open('r') as second:
            while True:
                fcntl.flock(first,fcntl.LOCK_EX)
                try:
                    fcntl.flock(second,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    fcntl.flock(first,fcntl.LOCK_UN)
                    time.sleep(2)
                    continue
                elapsed = time.time() - datetime.fromisoformat(doc['queued']).timestamp()
                return dispatch(elapsed)


if __name__=='__main__':
    if sys.argv[1:]==['hold']:
        hold()
    elif sys.argv[1:]==['follow-after-timeout']:
        sys.exit(follow_after_timeout())
    elif not sys.argv[1:]:
        sys.exit(queue())
    else:
        raise SystemExit('Usage: one_shot.py [follow-after-timeout]')
