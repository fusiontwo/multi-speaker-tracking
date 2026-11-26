"""Retain verified MERL test inputs on the project disk and hydrate them after a reboot."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_benchmark import restored_roster


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(folder, row):
    assert json.loads((folder/'manifest.json').read_bytes())==row
    for role, item in row['files'].items():
        assert item['file']==role+'.flac'
        if sha(folder/item['file'])!=item['sha256']:
            raise ValueError(f'Unexpected file content at {folder/item["file"]}')


@contextmanager
def exclusive(path):
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def run(speakers, action, follow):
    corpus = root/f'data/arraydps/merl-{speakers}mix-test'
    target = corpus.resolve()
    runtime = Path(os.environ['XDG_RUNTIME_DIR']).resolve()
    assert corpus.is_symlink() and target.parent==runtime and target.name.startswith(f'official-merl-{speakers}mix-')
    target.mkdir(exist_ok=True)
    cache = root/f'staging/merl-test-cache/{speakers}mix'
    cache.mkdir(parents=True,exist_ok=True)
    roster = restored_roster(speakers)
    with exclusive(cache/'cache.lock'):
        if action=='restore':
            with exclusive(target/'generation.lock'):
                count=0
                for row in roster:
                    name=f"{row['index']:04d}"
                    archived,live=cache/name,target/name
                    if not (archived/'manifest.json').is_file():
                        continue
                    verify(archived,row)
                    if live.exists():
                        verify(live,row)
                    else:
                        live.symlink_to(archived,target_is_directory=True)
                    count+=1
                print(f'Restored or verified {count}/{len(roster)} inputs for {speakers} speakers',flush=True)
            return
        complete=set()
        while True:
            before=len(complete)
            for row in roster:
                index=row['index']
                if index in complete:
                    continue
                name=f'{index:04d}'
                archived,live=cache/name,target/name
                if (archived/'manifest.json').is_file():
                    verify(archived,row)
                elif (live/'manifest.json').is_file():
                    with tempfile.TemporaryDirectory(dir=cache,prefix='.pack-') as tmp:
                        new=Path(tmp)/name
                        new.mkdir()
                        for member in ['manifest.json',*(f['file'] for f in row['files'].values())]:
                            shutil.copyfile(live/member,new/member)
                        verify(new,row)
                        new.rename(archived)
                else:
                    continue
                complete.add(index)
            if len(complete)!=before or not follow:
                print(f'Verified disk copies of {len(complete)}/{len(roster)} inputs for {speakers} speakers',flush=True)
            if len(complete)==len(roster) or not follow:
                return
            time.sleep(20)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('save','restore'))
    parser.add_argument('--speakers',type=int,required=True,choices=(2,3))
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    if args.follow and args.action!='save':
        parser.error('--follow requires save')
    run(args.speakers,args.action,args.follow)
