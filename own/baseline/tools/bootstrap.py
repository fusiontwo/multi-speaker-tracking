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


def checkout(key, root, *, compact_ctc=False, cuda_ctc=False):
    entry = LOCK[key]
    checkout_name = 'ts-asr-compact-ctc' if compact_ctc else key
    dest = root/'src'/('ts-asr-cuda-ctc' if cuda_ctc else checkout_name)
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
    patches = PATCH.get(key, []) + (['dicow-ctc-prefix-workspace.patch','dicow-release-previous-ctc.patch'] if compact_ctc else [])
    if cuda_ctc:
        patches.append('dicow-ctc-cuda-recurrence.patch')
    for patch_name in patches:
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
    parser.add_argument('--compact-ctc',action='store_true',help='Prepare a separate TS-ASR checkout for the DiCoW candidate-sized CTC workspace.')
    parser.add_argument('--cuda-ctc',action='store_true',help='Prepare the isolated CUDA CTC recurrence checkout.')
    args=parser.parse_args()
    if args.cuda_ctc:
        args.compact_ctc=True
    if args.compact_ctc and args.models!=['ts-asr']:
        parser.error('--compact-ctc takes the single source ts-asr')
    root=(BASE/'.artifacts').resolve()
    for kind in ('src','logs','outputs','models','data','env','docs'):
        (root/kind).mkdir(parents=True,exist_ok=True)
    for key in args.models or LOCK:
        checkout(key,root,compact_ctc=args.compact_ctc,cuda_ctc=args.cuda_ctc)
