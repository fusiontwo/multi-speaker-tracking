"""One subprocess at a time, durable state, per-job source snapshots and resource traces."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from aslbench.common import dump,append,sha

def run(args):
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    lock=(out/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dump(out/'runner.json',dict(pid=os.getpid(),started=time.time(),queue=str(args.queue),status='running'))
    state_path=out/'state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    child=None
    def stop(signum,frame):
        if child and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        dump(out/'runner.json',dict(pid=os.getpid(),status='interrupted',signal=signum,ended=time.time()))
        sys.exit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    while True:
        queue=json.loads(Path(args.queue).read_text())
        todo=[j for j in queue['jobs'] if state.get(j['id'],{}).get('status') not in ['completed','failed','blocked']]
        if not todo:
            status='finished_with_incomplete_items' if any(state[j['id']]['status']!='completed' for j in queue['jobs']) else 'queue_completed'
            dump(out/'runner.json',dict(pid=os.getpid(),status=status,ended=time.time(),
                 note='Queue completion is not equivalent to completion of every research-guide requirement. See coverage.json.'))
            break
        job=todo[0];jid=job['id'];folder=out/jid;folder.mkdir(exist_ok=True)
        dependencies=job.get('requires',[])
        missing=[d for d in dependencies if state.get(d,{}).get('status')!='completed']
        if missing:
            state[jid]=dict(status='blocked',reason=f'Failed or missing prerequisites: {missing}')
            dump(state_path,state);continue
        if shutil.disk_usage(ROOT).free<20*1024**3:
            state[jid]=dict(status='blocked',reason='Less than 20 GiB free disk reserve')
            dump(state_path,state);continue
        snapshot=folder/'source'
        if not snapshot.exists():
            shutil.copytree(ROOT/'aslbench',snapshot/'aslbench',ignore=shutil.ignore_patterns('__pycache__'))
            dump(folder/'source_hashes.json',{str(p.relative_to(snapshot)):sha(p) for p in snapshot.rglob('*.py')})
            vendor={}
            for name in ['notsofar','speakerbeam']:
                repo=ROOT/'vendor'/name
                vendor[name]=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
                                  patch=subprocess.check_output(['git','diff'],cwd=repo,text=True),
                                  hashes={str(p.relative_to(repo)):sha(p) for p in repo.rglob('*.py')})
            dump(folder/'vendor_provenance.json',vendor)
        env=os.environ.copy();env['ASL_ROOT']=str(ROOT)
        env['PYTHONPATH']=str(snapshot)+':'+str(ROOT/'vendor/notsofar')+':'+env.get('PYTHONPATH','')
        argv=[str(ROOT/a) if a.startswith(('results/','configs/','data/')) else a for a in job.get('args',[])]
        command=[sys.executable,'-u','-m',job['module'],*argv]
        dump(folder/'command.json',dict(command=command,scope=job.get('scope'),started=time.time()))
        print(time.strftime('%Y-%m-%d %H:%M:%S'),jid,'START',flush=True)
        with (folder/'stdout.log').open('a') as log:
            child=subprocess.Popen(command,cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state[jid]=dict(status='running',pid=child.pid,started=time.time(),scope=job.get('scope'))
            dump(state_path,state);start=time.monotonic()
            while child.poll() is None:
                try:
                    g=subprocess.run(['nvidia-smi','--query-gpu=timestamp,memory.used,utilization.gpu,power.draw',
                                      '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
                    append(folder/'resources.jsonl',dict(time=time.time(),gpu=g.stdout.strip(),
                           free_disk_bytes=shutil.disk_usage(ROOT).free,host_load_average=os.getloadavg()))
                except Exception as exc:append(folder/'resources.jsonl',dict(time=time.time(),monitor_error=type(exc).__name__))
                dump(out/'heartbeat.json',dict(job=jid,pid=child.pid,time=time.time(),elapsed=time.monotonic()-start))
                if time.monotonic()-start>job.get('timeout_seconds',43200):
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=20)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
                    break
                time.sleep(10)
        rc=child.wait();state[jid].update(status='completed' if rc==0 else 'failed',exit_code=rc,ended=time.time())
        dump(state_path,state);print(time.strftime('%Y-%m-%d %H:%M:%S'),jid,state[jid]['status'],flush=True)
        child=None

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--queue',default=str(ROOT/'configs/queue.json'))
    p.add_argument('--output',default='results/overnight_20261116')
    run(p.parse_args())
