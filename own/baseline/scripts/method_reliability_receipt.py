"""Check both immutable prior deliveries, and content-address the new qualification."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import tarfile

from evaluation.io import digest
from scripts.four_model_receipt import verify_prior

MEAS=Path('results/metrics/method_reliability')
LOG=Path('results/logs')
RECEIPT=LOG/'method_reliability_delivery.json'
SNAP=LOG/'method_reliability_source.tar.gz'


def files():
    paths=[*MEAS.rglob('*'),*LOG.glob('method_*.log'),*Path('experiments').glob('method_*.py'),
        *Path('scripts').glob('method_reliability*'),Path('tests/test_beyond_physical_batch.py'),
        Path('baselines/beyond_der/physical_batch.py'),*Path('results/observations').glob('six_method_reliability.*'),
        *Path('results/tables').glob('method_reliability*.csv'),Path('docs/method_reliability.md'),SNAP,
        Path('results/logs/four_model_environment.json')]
    return sorted({p for p in paths if p.is_file() and '__pycache__' not in p.parts})


def integrity():
    old=LOG/'four_model_validation_delivery.json'
    frozen=json.loads((MEAS/'freeze.json').read_text())
    assert digest(old)==frozen['previous']
    historic=json.loads(old.read_text())['files']
    for p,h in {**historic,**frozen['weights']}.items():
        assert digest(p)==h,p
    phase=Path('vendor/phasecoder/checkpoints/v1')
    h=hashlib.sha256()
    for p in sorted(phase.rglob('*')):
        if p.is_file():
            h.update(str(p.relative_to(phase)).encode())
            with p.open('rb') as f:
                for block in iter(lambda:f.read(1<<20),b''):
                    h.update(block)
    assert h.hexdigest()==json.loads((MEAS/'phasecoder/summary.json').read_text())['synthetic_direct_path']['weights']
    prior=verify_prior()
    assert len(historic)==frozen['files_checked'] and prior==frozen['other_archived']
    return dict(previous_delivery=digest(old),previous_files=len(historic),previous_independent=prior,phasecoder_tree=h.hexdigest())


def main(stage):
    info=integrity()
    if stage=='verify' or RECEIPT.exists():
        r=json.loads(RECEIPT.read_text())
        assert info==r['frozen']
        for name,h in r['files'].items():
            if digest(name)!=h:raise ValueError('Changed '+name)
        print('Verified',len(r['files']),'current artifacts and',info)
        return
    with tarfile.open(SNAP,'w:gz') as tar:
        for p in files():
            if p.parts[0] in ('scripts','experiments','baselines','tests','docs'):
                tar.add(p,arcname=str(p),recursive=False)
    r=dict(created=datetime.now(timezone.utc).isoformat(),frozen=info,
        base_source_commit=json.loads((MEAS/'freeze.json').read_text())['prior_git'],source_delta=digest(SNAP),
        system=platform.platform(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
        disk_free_bytes=shutil.disk_usage('.').free,files={str(p):digest(p) for p in files()})
    RECEIPT.write_text(json.dumps(r,indent=2))
    print('Sealed',len(r['files']),'artifacts')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['deliver','verify']);main(p.parse_args().stage)
