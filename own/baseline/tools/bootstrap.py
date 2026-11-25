"""Check out immutable upstream trees and apply the recorded upstream fixes."""
import argparse
import json
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parents[1]
LOCK = json.loads((BASE / 'locks/sources.json').read_text())
PATCH = {'phasecoder':['phasecoder-release.patch'],'dicow':['dicow-whisper-timestamps.patch'],
         'lseend':['lseend-oracle-sad-frames.patch','lseend-real-checkpoint.patch'],
         'ts-asr':['dicow-decode-only.patch','dicow-ctc-state-memory.patch']}


def git(repo, *args, **kwargs):
    return subprocess.run(['git','-C',str(repo),*args],check=True,**kwargs)


def checkout(key, root):
    entry = LOCK[key]
    dest = root/'src'/key
    if not dest.exists():
        dest.mkdir(parents=True)
        git(dest,'init','-q')
        git(dest,'remote','add','origin',entry['url'])
        git(dest,'fetch','--depth','1','origin',entry['commit'])
        git(dest,'checkout','--detach','FETCH_HEAD')
    actual=git(dest,'rev-parse','HEAD',capture_output=True,text=True).stdout.strip()
    if actual != entry['commit']:
        raise RuntimeError(f'{dest} is at {actual}, expected {entry["commit"]}')
    if (dest/'.gitmodules').is_file():
        git(dest,'submodule','update','--init','--recursive')
    for patch_name in PATCH.get(key, []):
        patch=str(BASE/'patches'/patch_name)
        applied=subprocess.run(['git','-C',str(dest),'apply','--reverse','--check',patch],
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode == 0
        if not applied:
            git(dest,'apply','--check',patch)
            git(dest,'apply',patch)
    print(key,actual,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='*')
    args=parser.parse_args()
    root=(BASE/'.artifacts').resolve()
    for kind in ('src','logs','outputs','models','data','env','docs'):
        (root/kind).mkdir(parents=True,exist_ok=True)
    for key in args.models or LOCK:
        checkout(key,root)
