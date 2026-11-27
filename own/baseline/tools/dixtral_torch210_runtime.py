"""Build a pinned CUDA 12.8/PyTorch 2.10 control alongside the active Dixtral GPU installation."""
import argparse
from email import message_from_bytes
import fcntl
import hashlib
from html.parser import HTMLParser
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urldefrag, urljoin, urlparse

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
import requests

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
lock_file = base/'locks/dixtral-torch210-cuda.json'
source = root/'env/dixtral-gpu'
torch_index = 'https://download.pytorch.org/whl/cu128/'
versions = {'torch':'2.10.0+cu128','torchaudio':'2.10.0+cu128','cuda-bindings':'12.9.4',
            'cuda-pathfinder':'1.2.2','triton':'3.6.0','nvidia-nccl-cu12':'2.27.5','nvidia-nvshmem-cu12':'3.4.5'}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]

    def handle_starttag(self,tag,attrs):
        if tag=='a':
            self.links.append(dict(attrs)['href'])


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def create_lock():
    assert sys.version_info[:2]==(3,12)
    tags=set(sys_tags())
    records={}
    for name,version in versions.items():
        if name in ('torch','torchaudio'):
            index=torch_index+name+'/'
            response=requests.get(index,timeout=30)
            response.raise_for_status()
            links=Links()
            links.feed(response.text)
            entries=[]
            for link in links.links:
                url, fragment=urldefrag(urljoin(index,link))
                filename=unquote(Path(urlparse(url).path).name)
                if not filename.startswith(name+'-'+version+'-cp312-cp312-') or 'x86_64' not in filename:
                    continue
                assert fragment.startswith('sha256=')
                with requests.get(url,headers={'Range':'bytes=0-0'},stream=True,timeout=30) as first:
                    first.raise_for_status()
                    size=int(first.headers['Content-Range'].split('/')[-1])
                entries.append(dict(filename=filename,url=url,sha256=fragment.removeprefix('sha256='),size=size))
        else:
            index=f'https://pypi.org/pypi/{name}/{version}/json'
            response=requests.get(index,timeout=30)
            response.raise_for_status()
            entries=[dict(filename=r['filename'],url=r['url'],sha256=r['digests']['sha256'],size=r['size'])
                     for r in response.json()['urls'] if r['filename'].endswith('.whl')]
        selected=[v for v in entries if parse_wheel_filename(v['filename'])[3]&tags]
        assert len(selected)==1,(name,selected)
        records[name]=dict(index=index,version=version,**selected[0])
    metadata=requests.get(records['torch']['url']+'.metadata',timeout=30)
    metadata.raise_for_status()
    requires=message_from_bytes(metadata.content).get_all('Requires-Dist')
    assert any('triton==3.6.0' in r for r in requires)
    return dict(source_commit=json.loads((base/'locks/sources.json').read_bytes())['dixtral']['commit'],
                requirements_sha256=sha(root/'src/dixtral/requirements.txt'),base_python=str(source/'bin/python'),
                pytorch_versions='https://pytorch.org/get-started/previous-versions/#v2100',torch_requires=requires,
                metadata_sha256=hashlib.sha256(metadata.content).hexdigest(),wheels=records)


def build(work,lock,base_environment,wheel_cache=None):
    requirements=root/'src/dixtral/requirements.txt'
    assert sha(requirements)==lock['requirements_sha256'] and sys.version_info[:2]==(3,12)
    work.mkdir(exist_ok=True,parents=True,mode=0o700)
    env=work/'venv'
    if not (env/'pyvenv.cfg').exists():
        subprocess.run(['/usr/bin/python3.12','-m','venv','--without-pip',str(env)],check=True)
    dest=env/'lib/python3.12/site-packages'
    original=base_environment/'lib/python3.12/site-packages'
    excluded=('torch','functorch','triton','nvidia','cuda','__pycache__')
    # Borrow immutable base packages. CUDA 12.8 libraries with different pinned releases get new installations.
    for item in original.iterdir():
        if item.name.startswith(excluded):
            continue
        out=dest/item.name
        if not out.exists():
            out.symlink_to(item)
    vendor=dest/'nvidia'
    vendor.mkdir(exist_ok=True)
    for item in (original/'nvidia').iterdir():
        path=vendor/item.name
        if item.name in ('nccl','nvshmem','__pycache__'):
            continue
        if item.is_file():
            if not path.exists() or path.is_symlink():
                private=vendor/(item.name+'.private')
                shutil.copy2(item,private)
                private.replace(path)
        elif not path.exists():
            path.symlink_to(item)
    for item in original.glob('nvidia_*.dist-info'):
        if not item.name.startswith('nvidia_nccl_') and not (dest/item.name).exists():
            (dest/item.name).symlink_to(item)
    (work/'tmp').mkdir(exist_ok=True)
    for name,row in lock['wheels'].items():
        receipt=work/(name+'-installed.json')
        if receipt.exists():
            assert json.loads(receipt.read_bytes())==row
            continue
        with tempfile.TemporaryDirectory(dir=work/'tmp') as tmp:
            wheel=Path(tmp)/row['filename']
            cached=wheel_cache/row['filename'] if wheel_cache else None
            if cached is not None and cached.is_file():
                wheel=cached
            else:
                with requests.get(row['url'],headers={'Range':f"bytes=0-{row['size']-1}"},stream=True,timeout=(15,75)) as response:
                    response.raise_for_status()
                    with wheel.open('wb') as stream:
                        for block in response.iter_content(chunk_size=4<<20):
                            stream.write(block)
            assert wheel.stat().st_size==row['size'] and sha(wheel)==row['sha256'],name
            subprocess.run([shutil.which('pip'),'--python',str(env/'bin/python'), 'install','--no-deps','--no-index',
                            '--no-compile','--no-cache-dir',str(wheel)],check=True,
                           env=dict(os.environ,TMPDIR=str(work/'tmp'),PIP_DISABLE_PIP_VERSION_CHECK='1'))
        receipt.write_text(json.dumps(row,indent=2)+'\n')
        print('Installed verified',name,flush=True)
    script="""import importlib.metadata as m,json,sys
from packaging.requirements import Requirement
import torch, torchaudio
values={}
for raw in json.loads(sys.argv[1]):
 r=Requirement(raw)
 if r.marker and not r.marker.evaluate():continue
 v=m.version(r.name)
 assert r.specifier.contains(v,prereleases=True),(r,v)
 values[r.name]=v
print(json.dumps(dict(torch=torch.__version__,torchaudio=torchaudio.__version__,cuda=torch.version.cuda,
                      python=sys.executable,requirements=values),indent=2))
"""
    all_requires=requirements.read_text().splitlines()+lock['torch_requires']
    result=subprocess.check_output([str(env/'bin/python'),'-c',script,json.dumps(all_requires)],text=True)
    state=json.loads(result)
    assert state['torch']==state['torchaudio']=='2.10.0+cu128' and state['cuda']=='12.8'
    (work/'runtime.json').write_text(result)
    print(state['torch'],state['torchaudio'],state['cuda'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('lock','build'))
    parser.add_argument('--work',type=Path)
    parser.add_argument('--independent',action='store_true',help='Use the existing independent installation for unchanged dependencies.')
    parser.add_argument('--wheel-cache',type=Path,help='Optional directory of downloaded release wheels. All files are verified against the package index hashes.')
    args=parser.parse_args()
    if args.action=='lock':
        manifest=create_lock()
        if lock_file.exists():
            assert json.loads(lock_file.read_bytes())==manifest
        else:
            lock_file.write_text(json.dumps(manifest,indent=2)+'\n')
    else:
        if args.work is None:
            suffix='-independent' if args.independent else ''
            args.work=Path('/dev/shm')/f'dixtral-torch210-{os.getuid()}{suffix}'
        base_environment=root/'env/dixtral-independent' if args.independent else source
        assert sys.prefix==str(base_environment) or Path(sys.prefix).resolve()==base_environment.resolve()
        args.work.mkdir(exist_ok=True,mode=0o700)
        with (args.work/'.build.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            build(args.work.resolve(),json.loads(lock_file.read_bytes()),base_environment,args.wheel_cache)
