"""Seal the overnight snapshot after its configured cutoff and recheck source integrity."""
import csv,datetime,hashlib,json,os,sqlite3,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[2];rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');run=root/'runs'/rid
cutoff=datetime.datetime.fromisoformat(json.loads((run/'configs/plan.json').read_text())['deadline'])
if datetime.datetime.now().astimezone()<cutoff:raise SystemExit('The inference cutoff has not arrived.')
env=os.environ|{'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':':'.join(map(str,[root,root/'common/evaluation',root/'evaluation'])),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
def put(p,x):
    t=p.with_name(p.name+'.new');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
subprocess.run([sys.executable,'common/utils/resource_receipt.py'],cwd=root,env=env,check=True)
for unit in ['proposal-overnight-20261203-safe','proposal-overnight-astra-serial','proposal-overnight-astra-selective','proposal-overnight-astra-enrollment','proposal-overnight-scores','proposal-overnight-snapshot']:
    subprocess.run(['systemctl','--user','stop',unit],capture_output=True)
(run/'checkpoints/E03_final').write_text(now()+'\n')
put(run/'closed.json',dict(cutoff=cutoff.isoformat(),stopped_at=now(),state='scoring committed records'))
errors=[]
with (run/'logs/closeout.log').open('a',buffering=1) as log:
    def run_one(cmd):
        log.write(now()+' '+' '.join(map(str,cmd))+'\n');log.flush()
        rc=subprocess.run(list(map(str,cmd)),cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc:errors.append(dict(command=list(map(str,cmd)),returncode=rc))
    run_one([sys.executable,'common/utils/integrity.py',run/'environment/original_sha256.csv','--verify',
             '--also-verify',run/'environment/model_cache_sha256.csv','--receipt',run/'environment/final_input_verification.json'])
    run_one([sys.executable,'common/utils/rolling_results.py','--once'])
    receipt=json.loads((run/'checkpoints/rolling_receipt.json').read_text())
    errors.extend(receipt['failed'])
    run_one([root/'evaluation/.venv/bin/python','common/utils/final_report.py'])
summary={'cutoff':cutoff.isoformat(),'finished':now(),'state':'sealed' if not errors else 'sealed with listed validation failures','errors':errors}
put(run/'closed.json',summary)
subprocess.run([sys.executable,'common/utils/progress.py'],cwd=root,env=env,check=True)
# Artifact identifiers include per-utterance predictions and the precise code, with no large audio copy.
targets=[root/'common',root/'experiments',root/'figures/overnight'/rid,root/'reports/overnight'/rid,run]
p=run/'artifact_sha256.csv';tmp=p.with_suffix('.partial')
with tmp.open('w') as dest:
    w=csv.writer(dest);w.writerow(['path','bytes','sha256'])
    for base in targets:
        for f in sorted(base.rglob('*')):
            if f in [p,tmp] or not f.is_file() or '__pycache__' in f.parts or f.suffix in ['.pyc','.lock','.partial'] or f.name.endswith(('-shm','-wal')):continue
            if f.suffix=='.sqlite':
                with sqlite3.connect(f) as db:db.execute('pragma wal_checkpoint(truncate)')
            with f.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
            w.writerow([f.relative_to(root),f.stat().st_size,sha])
tmp.replace(p)
# Remove only this run's temporary user-level startup links once its artifacts are sealed.
boot_unit='proposal-overnight-20261203-boot.service'
installed=Path.home()/'.config/systemd/user'/boot_unit
if installed.is_symlink() and installed.resolve()==(run/'configs'/boot_unit).resolve():
    subprocess.run(['systemctl','--user','disable',boot_unit],check=True)
if errors:raise SystemExit(1)
