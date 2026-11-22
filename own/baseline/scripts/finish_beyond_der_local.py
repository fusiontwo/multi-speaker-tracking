"""Finish already authorized local training, locked evaluation and loss analysis.

Every subprocess has its own immutable command/exit receipt. A waiting/running
job is never marked complete. Stops on the first failed dependency or stage.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/'results/logs/beyond_der_local_workflow.json'
PYTHON = str(ROOT/'.venv-gpu/bin/python')


def state(stage, status, **extra):
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(stage=stage,status=status,updated_unix=time.time(),
        original_paper_reproduction_complete=False,**extra),indent=2))
    temporary.replace(STATE)


def run(name, command):
    receipt = ROOT/f'results/logs/{name}_receipt.json'
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result.get('status') == 'completed' and result.get('returncode') == 0:
            return
        raise RuntimeError('Previous noncompleted stage retained: '+name)
    state(name,'running',command=command)
    subprocess.run([PYTHON,'-m','scripts.run_logged_job',
        '--log',str(ROOT/f'results/logs/{name}.log'),'--receipt',str(receipt),'--',*command],cwd=ROOT,check=True)


def wait_for_initial_training():
    required = ['beyond_der_local_baseline_training','beyond_der_local_hybrid_alpha1_training']
    while True:
        receipts = {name:json.loads((ROOT/f'results/logs/{name}_receipt.json').read_text()) for name in required}
        if any(r['status']=='failed' for r in receipts.values()):
            raise RuntimeError('Initial local training failed; dependency receipts retained')
        if all(r['status']=='completed' and r['returncode']==0 for r in receipts.values()):
            return
        state('initial_training','waiting',dependencies={name:r['status'] for name,r in receipts.items()})
        time.sleep(15)


def average_and_evaluate(profile):
    folder = ROOT/f'checkpoints/beyond_der_local_{profile}'
    if not (folder/'completion.json').exists():
        raise RuntimeError('Training completion marker absent')
    run('beyond_der_'+profile+'_average',[PYTHON,'-m','baselines.beyond_der.run','average',
        '--index',str(folder/'validation_index.json'),'--output',str(folder/'averaged.pt')])
    run('beyond_der_'+profile+'_evaluation',[PYTHON,'-m','experiments.beyond_der_local','evaluate',
        '--profile',profile,'--training',str(folder),'--checkpoint',str(folder/'averaged.pt')])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-alpha2',action='store_true',help='Explicit exact checkpoint continuation after an interrupted stage; separate receipt')
    args=parser.parse_args()
    try:
        wait_for_initial_training()
        for profile in ['baseline','hybrid_alpha1']:
            average_and_evaluate(profile)
        run('beyond_der_local_pair_analysis',[PYTHON,'-m','experiments.beyond_der_local_analysis',
            '--profiles','baseline','hybrid_alpha1'])
        run('beyond_der_local_hybrid_alpha2_training'+('_resume_v2' if args.resume_alpha2 else ''),[PYTHON,'-m','baselines.beyond_der.train_cached',
            '--datasets','mcorec','notsofar','--config','baselines/beyond_der/train_alpha2_config.json',
            '--initialize','checkpoints/beyond_der_local_hybrid_alpha1/averaged.pt',
            '--output','checkpoints/beyond_der_local_hybrid_alpha2','--device','cuda']+(['--resume'] if args.resume_alpha2 else []))
        average_and_evaluate('hybrid_alpha2')
        run('beyond_der_local_triple_analysis',[PYTHON,'-m','experiments.beyond_der_local_analysis'])
        state('finished','completed_local_training_and_evaluation',profiles=3,
            result='results/metrics/beyond_der_local/analysis_triple/summary.json')
    except Exception as error:
        state('failed','failed',exception_type=type(error).__name__,reason=str(error))
        raise


if __name__=='__main__':
    main()
