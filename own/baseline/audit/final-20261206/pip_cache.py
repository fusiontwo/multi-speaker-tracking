"""Retain current public installer responses in RAM only if an exact separately downloadable copy is available."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import urlsplit
from zipfile import ZipFile,is_zipfile
from email.parser import BytesParser
import os
import shutil
import sys
import tempfile
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'followup-20261205'))
import reclaim_wheels as old
mem=Path('/dev/shm/baseline-public-pip-20261206')
memo=here/'installer-cache.jsonl'
def run():
    mem.mkdir(mode=0o700,exist_ok=True)
    for p in sorted(old.cache_dir.rglob('*.body'),key=lambda f:f.stat().st_size if f.exists() else 0,reverse=True):
        if not p.is_file() or p.is_symlink() or p.stat().st_nlink!=1 or p.stat().st_size<2_000_000 or not is_zipfile(p):continue
        with ZipFile(p) as z:
            names=[k for k in z.namelist() if k.endswith('.dist-info/METADATA')]
            if len(names)!=1:continue
            with z.open(names[0]) as meta:m=BytesParser().parse(meta,headersonly=True)
        name=m['Name'].lower().replace('_','-');ver=m['Version']
        if name not in old.allowed|{'fonttools','cython','torchvision'}:continue
        try:
            with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            url=old.public_files(name,ver).get(digest)
            if not url and name=='torch' and ver=='2.5.1+cpu':
                url='https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp311-cp311-linux_x86_64.whl'
                with urlopen(url,timeout=15) as r:
                    if hashlib.file_digest(r,'sha256').hexdigest()!=digest:continue
            if not url or urlsplit(url).hostname not in {'download.pytorch.org','download-r2.pytorch.org','files.pythonhosted.org'}:continue
            with urlopen(Request(url,headers={'Range':'bytes=0-0'}),timeout=10) as resp:
                if not ((resp.status==206 and resp.headers.get('Content-Range')==f'bytes 0-0/{p.stat().st_size}') or (resp.status==200 and int(resp.headers.get('Content-Length',0))==p.stat().st_size)):continue
        except (OSError,ValueError):continue
        target=mem/(p.name+'.wheel')
        shutil.copy2(p,target)
        with target.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
        s=p.stat()
        with memo.open('a') as f:print(json.dumps(dict(path=str(p),target=str(target),sha256=digest,url=url,size=s.st_size)),file=f,flush=True);os.fsync(f.fileno())
        link=p.with_suffix('.baseline-link')
        link.symlink_to(target);os.replace(link,p)
if __name__=='__main__':run()
