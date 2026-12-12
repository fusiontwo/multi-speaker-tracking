"""Refresh statistical reports from committed checkpoints; inference remains separately bounded."""
from pathlib import Path
import datetime,fcntl,json,os,subprocess,sys,time
root=Path(__file__).resolve().parents[2];rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');run=root/'runs'/rid
env=os.environ|{'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':':'.join(str(p) for p in [root,root/'common/evaluation',root/'evaluation'])}
py=str(root/'evaluation/.venv/bin/python')
def src(i,k):return str(next((root/'experiments').glob(f'E{i:02}_*'))/'src'/(k+'.py'))
def do(paths):
    log=run/'logs/rolling_analysis.log';errors=[]
    with log.open('a',buffering=1) as f:
        for p in paths:
            f.write(datetime.datetime.now().astimezone().isoformat()+' '+str(p)+'\n');f.flush()
            c=subprocess.run([py,'-u',str(p)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
            if c.returncode:errors.append(str(p));f.write('FAILED '+str(c.returncode)+'\n')
    return errors
def update():
    paths=[src(i,name) for i,name in [(3,'analyze'),(3,'runtime_score'),(3,'original_replay_score'),(3,'within_run'),(3,'context_interaction'),(3,'astra_panel'),(3,'strata'),(3,'validation_selection'),(3,'oracle_candidates'),(2,'analyze'),(2,'external_score'),(2,'paired_doses'),(2,'astra_dose_score'),(2,'local_dose_score'),(2,'high_dose_score'),(2,'dose_interaction'),(8,'main'),(8,'contrast'),(8,'matched_arrays'),(8,'ami_annotations'),(8,'wolf_score'),(8,'earnings_score'),(1,'selection'),(9,'cross'),(9,'wolf_twelve_score'),(9,'probe_score'),(9,'target_transcript'),(10,'language_scores'),(10,'language_consistency'),(11,'paired'),(11,'token_fusion'),(11,'astra_select_score'),(6,'stability_analysis'),(6,'compare_encoders'),(7,'language_implementations'),(14,'causal_policy'),(14,'retain_core_score'),(14,'endpoint_score'),(14,'equal_budget'),(1,'enrich'),(12,'main'),(12,'score_language'),(12,'routed_score'),(12,'risk_transfer'),(12,'reference_scorer')]]
    if (run/'checkpoints/batch_4b-control.sqlite').is_file():
        paths.extend(['common/evaluation/small_model_control.py',src(12,'score_small_language')])
    return do(paths+['common/statistics/cohort_sensitivity.py','common/visualization/figures.py','common/utils/progress.py','common/utils/validate.py','common/utils/scored_status.py','common/utils/write_reports.py','common/utils/progress.py'])
if __name__=='__main__':
    lock=(run/'rolling.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=datetime.datetime.fromisoformat(json.loads((run/'configs/plan.json').read_text())['deadline']).timestamp()
    oneshot='--once' in sys.argv
    while True:
        errors=update()
        mark=run/'checkpoints/rolling_receipt.json';temp=mark.with_suffix('.partial');temp.write_text(json.dumps(dict(timestamp=datetime.datetime.now().astimezone().isoformat(),failed=errors),indent=2));temp.replace(mark)
        if oneshot or time.time()>=deadline or (run/'closed.json').exists():break
        time.sleep(min(1200,max(1,deadline-time.time())))
