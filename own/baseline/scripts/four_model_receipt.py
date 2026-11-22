"""Freeze measurement code and verify comparison inputs without changing the previous release."""
import argparse
import datetime
import json
import platform
import shutil
import subprocess
from pathlib import Path
from evaluation.io import digest
from scripts.provenance import source_hashes
from scripts.serial_experiments import save

LOG=Path('results/logs')
BASE=Path('results/metrics/four_model_validation')
SRC=LOG/'source_snapshots/four_model_validation'
PROOF=LOG/'four_model_source.json'
RELEASE=LOG/'four_model_validation_delivery.json'

def read(p):return json.loads(Path(p).read_text())
def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
def snapshot():
    files=source_hashes();prior=read(LOG/'paper_qualification_source.json');old=Path(prior['repository'])
    assert git(old,'rev-parse','HEAD')==prior['commit']
    parent_commit=prior['commit']
    if PROOF.exists():
        oldproof=read(PROOF)
        if git(SRC,'rev-parse','HEAD')!=oldproof['commit']:raise ValueError('Unexpected snapshot change')
        if read(SRC/'SOURCE_MANIFEST.json')['source_hashes']==files:return oldproof
        if RELEASE.exists():raise ValueError('Delivered source differs; start a separately named release')
        parent_commit=oldproof['commit']
    else:
        subprocess.run(['git','clone','--local','--quiet',str(old.resolve()),str(SRC)],check=True)
        git(SRC,'remote','remove','origin')
    oldfiles=read(SRC/'SOURCE_MANIFEST.json')['source_hashes']
    for rel in oldfiles.keys()-files.keys():(SRC/rel).unlink()
    for rel,h in files.items():
        target=SRC/rel
        if oldfiles.get(rel)!=h:
            target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(rel,target)
        if digest(target)!=h:raise ValueError(rel)
    save(SRC/'SOURCE_MANIFEST.json',dict(source_hashes=files))
    git(SRC,'add','--all')
    git(SRC,'-c','user.name=Local reproduction','-c','user.email=reproduction@localhost','-c','commit.gpgsign=false','commit','--quiet','-m','Validate four complementary multi-speaker baselines on frozen cohorts')
    receipt=dict(parent=parent_commit,frozen_main_parent=prior['commit'],repository=str(SRC),commit=git(SRC,'rev-parse','HEAD'),source_files=len(files),
        changed=[k for k in files if files[k]!=oldfiles.get(k)],manifest=digest(SRC/'SOURCE_MANIFEST.json'))
    save(PROOF,receipt);return receipt

def verify_prior():
    allfiles=dict(read(BASE/'main_freeze.json')['files'])
    old=read(LOG/'paper_qualification_delivery.json')
    for key in ('files','code','historical_report_hashes'):allfiles.update(old[key])
    for rel,h in allfiles.items():
        if digest(rel)!=h:raise ValueError('Prior paper release differs '+rel)
    return len(allfiles)
def environment():
    script='import importlib.metadata as m,json,platform;print(json.dumps(dict(python=platform.python_version(),packages=sorted((d.metadata["Name"],d.version) for d in m.distributions() if d.metadata["Name"]))))'
    envs={env:json.loads(subprocess.check_output([env+'/bin/python','-c',script],text=True)) for env in ('.venv','.venv-gpu','.venv-phasecoder')}
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    save(LOG/'four_model_environment.json',dict(environments=envs,gpu=gpu,kernel=platform.release(),platform=platform.platform(),
        commands='scripts/four_model_validation.sh',seed_array_and_training=2026,cohort_seed=20261123,bootstrap_seed=2026,
        runtime='GPU modules use .venv-gpu with .venv site-packages appended. PhaseCoder runs on JAX CPU. ASR in the four-model follow-up uses CPU int8 Large-v3-turbo.'))
def deliver():
    n=verify_prior();s=snapshot()
    if RELEASE.exists():
        r=read(RELEASE)
        for p,h in r['files'].items():
            if digest(p)!=h:raise ValueError('Changed delivered measurement '+p)
        return
    environment();files={};direct=[PROOF,LOG/'four_model_environment.json',*Path('results/tables').glob('final_six_*.csv'),
        *Path('results/tables').glob('four_*.csv'),*Path('results/observations').glob('final_six_baseline_qualification.*'),
        *LOG.glob('four_*.log')]
    for f in direct:
        if f.is_file():files[str(f)]=digest(f)
    for f in sorted(BASE.rglob('*')):
        if f.is_file():files[str(f)]=digest(f)
    fixed=read(BASE/'patse/source_cache.json')['sources']
    for v in fixed.values():
        if digest(v['stored'])!=v['sha256']:raise ValueError(v['stored'])
    summaries=['patse/test.json','patse/transfer/locata.json','patse/transfer/asr.json','beyond/summary.json','beyond/decoupled/summary.json',
        'beyond/averaging/dev.json','arraydps/summary.json','arraydps/aligned_source_summary.json','phasecoder/summary.json']
    assert all(str(BASE/f) in files for f in summaries)
    assert len(list((BASE/'arraydps').glob('case_*/score.json')))==36
    assert (Path('results/observations')/'final_six_baseline_qualification.pdf').stat().st_size>10000
    save(RELEASE,dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),commit=s['commit'],prior_evidence_verified=n,
        documents=['results/observations/final_six_baseline_qualification.pdf','results/tables/final_six_baseline_qualification.csv','results/tables/final_six_axis_evidence.csv'],
        persistent_source_inputs_verified=len(fixed),disk_free_bytes=shutil.disk_usage('.').free,files=files))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','deliver','verify-prior']);stage=ap.parse_args().stage
    if stage=='freeze':snapshot()
    elif stage=='deliver':deliver()
    else:print('verified',verify_prior())
