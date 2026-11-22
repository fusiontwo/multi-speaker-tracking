"""Complete authorized analyses only after the real three-stage workflow succeeds.

Every command has an execution receipt. Visual inspection remains a separate,
explicit task; this script never certifies unseen figures or report pages.
"""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON=str(ROOT/'.venv/bin/python')
STATE=ROOT/'results/logs/beyond_der_postprocessing_workflow.json'


def state(stage,status,**extra):
    temp=STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(stage=stage,status=status,updated_unix=time.time(),
        original_paper_reproduction_complete=False,**extra),indent=2))
    temp.replace(STATE)


def run(name,module,*args):
    receipt=ROOT/('results/logs/'+name+'_receipt.json')
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['status']=='completed' and saved['returncode']==0:return
        raise RuntimeError('Retaining previous noncompleted stage: '+name)
    command=[PYTHON,'-m',module,*args]
    state(name,'running',command=command)
    subprocess.run([PYTHON,'-m','scripts.run_logged_job','--log',str(ROOT/('results/logs/'+name+'.log')),
        '--receipt',str(receipt),'--',*command],cwd=ROOT,check=True)


def main():
    try:
        while True:
            workflow=json.loads((ROOT/'results/logs/beyond_der_local_workflow.json').read_text())
            if workflow['status']=='failed':raise RuntimeError('Training/evaluation workflow failed; retained its evidence')
            if workflow['status']=='completed_local_training_and_evaluation':
                # An outer terminal supervisor can exit while the controller
                # survives. Require its final state AND actual stage receipts;
                # never fabricate a successful outer process exit.
                names=['beyond_der_local_triple_analysis']
                for profile in ['baseline','hybrid_alpha1','hybrid_alpha2']:
                    train='beyond_der_local_'+profile+'_training'
                    if profile=='hybrid_alpha2' and (ROOT/('results/logs/'+train+'_resume_v2_receipt.json')).exists():
                        train+='_resume_v2'
                    names += [train,'beyond_der_'+profile+'_average','beyond_der_'+profile+'_evaluation']
                for name in names:
                    receipt=json.loads((ROOT/('results/logs/'+name+'_receipt.json')).read_text())
                    assert receipt['status']=='completed' and receipt['returncode']==0,name
                break
            state('training_and_evaluation','waiting',dependency='controller final state plus every individual successful stage receipt')
            time.sleep(15)
        run('beyond_der_hybrid_alpha2_scorer_parity','scripts.validate_beyond_der_metrics','--profiles','hybrid_alpha2')
        run('beyond_der_learning_triple','experiments.beyond_der_learning_curves','--profiles','baseline','hybrid_alpha1','hybrid_alpha2')
        run('beyond_der_local_triple_observations','experiments.beyond_der_observations','--tag','triple')
        run('beyond_der_local_triple_conditions','experiments.beyond_der_failure_conditions','--tag','triple')
        run('beyond_der_local_triple_calibration','experiments.beyond_der_calibration','--tag','triple')
        run('completion_audit_after_local_training','scripts.refresh_completion_audit')
        run('completion_followup_validation_after_local_training','scripts.validate_completion_followup')
        run('reports_after_local_training','scripts.reports')
        state('analyses_and_reports','completed_pending_explicit_visual_inspection')
    except Exception as error:
        state('failed','failed',exception_type=type(error).__name__,reason=str(error))
        raise


if __name__=='__main__':main()
