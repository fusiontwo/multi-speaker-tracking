"""Capture this final evaluation on top of the archived, verified source commit."""
import json
from pathlib import Path
import shutil
import subprocess

from evaluation.io import digest
from scripts.provenance import source_hashes
from scripts.serial_experiments import save

ROOT=Path.cwd()
LOG=ROOT/'results/logs'
REPO=LOG/'source_snapshots/paper_qualification'
RECEIPT=LOG/'paper_qualification_source.json'


def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()


def main():
    files=source_hashes()
    parent=json.loads((LOG/'own_source_snapshot.json').read_text())
    prior=ROOT/parent['repository']
    if git(prior,'rev-parse','HEAD')!=parent['commit']:
        raise ValueError('Historical snapshot changed')
    if RECEIPT.exists():
        old=json.loads(RECEIPT.read_text())
        if git(REPO,'rev-parse','HEAD')!=old['commit'] or json.loads((REPO/'SOURCE_MANIFEST.json').read_text())['source_hashes']!=files:
            raise ValueError('Previously finalized qualification source differs')
        return
    subprocess.run(['git','clone','--local','--quiet',str(prior),str(REPO)],check=True)
    git(REPO,'remote','remove','origin')
    past=json.loads((REPO/'SOURCE_MANIFEST.json').read_text())['source_hashes']
    for name in past.keys()-files.keys():
        (REPO/name).unlink()
    for name,h in files.items():
        dst=REPO/name
        if past.get(name)!=h:
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dst)
        if digest(dst)!=h:raise ValueError(name)
    save(REPO/'SOURCE_MANIFEST.json',dict(source_hashes=files))
    git(REPO,'add','--all')
    git(REPO,'-c','user.name=Local research snapshot','-c','user.email=local@localhost',
        '-c','core.hooksPath=/dev/null','-c','commit.gpgsign=false','commit','--quiet','-m','Freeze six local paper comparisons and scoring')
    if git(REPO,'status','--porcelain'):raise ValueError('Uncommitted snapshot')
    save(RECEIPT,dict(repository=str(REPO.relative_to(ROOT)),parent=parent['commit'],commit=git(REPO,'rev-parse','HEAD'),
                      manifest_sha256=digest(REPO/'SOURCE_MANIFEST.json'),source_files=len(files),
                      new_or_changed_files=sorted(p for p in files if past.get(p)!=files[p]),
                      scope='Full local project source over the previous snapshot. Data, parameters and outcomes are separately hashed in delivery and inference receipts.'))


if __name__=='__main__':
    main()
