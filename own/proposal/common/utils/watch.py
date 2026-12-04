"""Keep the run's resource and progress journal current until completion or its deadline."""
import csv,datetime,json,os,sqlite3,subprocess,sys,time
from pathlib import Path
from run import update
root=Path(__file__).resolve().parents[2];rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');run=root/'runs'/rid
deadline=datetime.datetime.fromisoformat(json.loads((run/'configs/plan.json').read_text())['deadline']).timestamp()
while time.time()<deadline and not (run/'closed.json').exists():
    subprocess.run([sys.executable,str(Path(__file__).with_name('progress.py'))],stdout=subprocess.DEVNULL,check=True)
    live=json.loads((run/'master_summary.json').read_text());progress=live['inference_progress'];now=live['timestamp']
    mem={k:int(v.split()[0]) for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
    gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
    journal=run/'logs/resource_progress.jsonl'
    with journal.open('a') as f:f.write(json.dumps(dict(time=now,available_ram_kib=mem['MemAvailable'],load_1m=os.getloadavg()[0],gpu_util_free_mib=gpu,progress=progress))+'\n')
    e3=next((root/'experiments').glob('E03_*'))/'results'/rid/'30b.sqlite'
    if e3.exists() and not (run/'checkpoints/E03_final').exists():
        con=sqlite3.connect('file:'+str(e3)+'?mode=ro',uri=True)
        n=con.execute('select count(*) from records').fetchone()[0];con.close()
        update('E03',status='RUNNING',end_time='',expected_samples=9922,processed_samples=n,verification_status='30B target × condition decisions; model-specific coverage in master_summary.json',next_action='Continue local comparisons; Astra context progress '+str(progress.get('E03_Astra',0))+'/282')
    selection=next((root/'experiments').glob('E11_*'))/'results'/rid/'selective_astra'
    dose=next((root/'experiments').glob('E02_*'))/'results'/rid/'astra_dose'
    attempted=run/'checkpoints/astra_enrollment_autostart.json'
    if (selection/'calls_complete.json').exists() and (dose/'blind_requests.json').exists() and not (dose/'calls_complete.json').exists() and not attempted.exists() and not (run/'checkpoints/astra_quota_blocked.json').exists():
        code=subprocess.run(['systemctl','--user','start','proposal-overnight-20261203-boot.service'],capture_output=True)
        attempted.write_text(json.dumps(dict(time=now,returncode=code.returncode))+'\n')
    time.sleep(60)
