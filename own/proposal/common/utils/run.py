"""Run an experiment component and atomically update its durable status."""
import argparse,csv,datetime,fcntl,json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
run=root/'runs'/rid
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def update(eid,**values):
    path=run/'experiment_status.csv'
    with (run/'status.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with path.open() as f: rows=list(csv.DictReader(f))
        row=next(r for r in rows if r['experiment_id']==eid)
        if not row['start_time']:row['start_time']=now()
        row.update(values)
        tmp=path.with_suffix('.partial')
        with tmp.open('w') as f:
            w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
        tmp.replace(path)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('id');p.add_argument('component',default='main',nargs='?')
    args=p.parse_args()
    base=next((root/'experiments').glob(args.id+'_*')); script=base/'src'/(args.component+'.py')
    log=run/'logs'/(args.id+'_'+args.component+'.log')
    env=os.environ|{'PYTHONPATH':os.pathsep.join([str(root),str(root/'common/evaluation'),str(root/'evaluation')]),'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','CUDA_VISIBLE_DEVICES':''}
    update(args.id,status='RUNNING',end_time='',next_action='Execute '+args.component)
    with log.open('a',buffering=1) as f:
        f.write(now()+' START '+str(script)+'\n');f.flush()
        rc=subprocess.call([sys.executable,'-u',str(script)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
        f.write(now()+f' END {rc}\n')
    if rc:
        update(args.id,status='FAILED',end_time=now(),blocker='See '+str(log.relative_to(root)),next_action='Diagnose and resume')
        sys.exit(rc)
    receipt=base/'results'/rid/(args.component+'_status.json')
    if not receipt.exists():raise RuntimeError('Missing component receipt')
    update(args.id,end_time=now(),**json.loads(receipt.read_text()))
