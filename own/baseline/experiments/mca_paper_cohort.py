"""Prospectively extend the frozen local four-stream NOTSOFAR system."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

from evaluation.io import digest
from experiments.mca_frozen_evaluation import ACCEPT, LOCK, MODEL, read
from scripts.serial_experiments import save

OUT = Path('results/metrics/paper_qualification/mca')
PLAN = OUT / 'cohort.json'


def freeze():
    original = read(LOCK)
    ranked = sorted(original['eligible'], key=lambda s: sha256((original['seed']+'|'+s).encode()).hexdigest())
    assert original['selected'] == ranked[0]
    meetings = {s: original['eligible'][s] for s in ranked[1:5]}
    plan = dict(original_freeze=digest(LOCK), earlier_test=ranked[0], meetings=meetings,
                order=ranked[1:5], selection='Next four ranks in the original eligible roster; no outcome selection or replacement.',
                endpoints='Primary pooled tcpWER and descriptive macro mean, paired edits, missing mapped speakers and duplicate word pairs.',
                split='Release test, held out from local MCA training, debugging and selection. Other methods may have processed the audio.')
    if PLAN.exists():
        if read(PLAN) != plan:
            raise ValueError('Frozen cohort differs')
    else:
        if any((MODEL/s).exists() for s in meetings):
            raise ValueError('Candidate has an existing MCA inference directory')
        OUT.mkdir(parents=True, exist_ok=True)
        save(PLAN, plan)
    return plan


def evaluate(session):
    plan = freeze()
    src = read(LOCK)
    for p, expected in src['file_sha256'].items():
        if digest(p) != expected:
            raise ValueError(f'Frozen file changed: {p}')
    root = MODEL/session
    device = plan['meetings'][session]
    if shutil.disk_usage(MODEL).free < 3 * 1024**3:
        raise RuntimeError('Less than 3 GiB free before meeting')
    from baselines.mca_dcf_ds import infer_four_stream
    from experiments.mca_rttm_words import main as score
    from experiments.mca_rttm_error_audit import main as audit
    if not (root/'complete.json').exists():
        infer_four_stream.main(['--model-dir',str(MODEL),'--session',session,'--recording',device,
                                '--output',str(root),'--acceptance',str(ACCEPT)])
    score(root)
    audit(root)
    save(OUT/(session+'.json'), dict(meeting=session, device=device, plan=digest(PLAN),
         artifacts={str(p):digest(p) for p in [root/'complete.json',root/'rttm_asr/summary.json',root/'rttm_asr/error_audit.json']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['freeze','run','meeting'])
    p.add_argument('session',nargs='?')
    a = p.parse_args()
    plan = freeze()
    if a.stage == 'run':
        for session in plan['order']:
            print(session, flush=True)
            subprocess.run([sys.executable,'-u','-c','import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("experiments.mca_paper_cohort",run_name="__main__")','meeting',session], check=True)
    elif a.stage == 'meeting':
        evaluate(a.session)
    else:
        print(plan['order'])
