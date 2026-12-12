"""Evict public HTTP wheel responses only after confirming an exact downloadable replacement."""
from email.parser import BytesParser
from functools import cache
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile, is_zipfile

here=Path(__file__).resolve().parent
cache_dir=Path.home()/'.cache/pip/http-v2'
allowed={'torch','numpy','pyarrow','scipy','cmake','uv','pandas','transformers','tokenizers','onnxruntime','setuptools','sympy','lxml','pillow','scikit-learn','matplotlib','numba','llvmlite','hf-xet','grpcio','safetensors','pyyaml','sentencepiece','pydantic-core','soundfile'}
receipts=here/'reclaimed-wheel-cache.jsonl'
class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.urls={}
    def handle_starttag(self,tag,attrs):
        href=dict(attrs).get('href','')
        if tag=='a' and '#sha256=' in href:
            u,h=href.rsplit('#sha256=',1)
            self.urls[h]=urljoin('https://download.pytorch.org/whl/cpu/torch/',u)

@cache
def public_files(name,version):
    if name=='torch' and version.endswith('+cpu'):
        with urlopen('https://download.pytorch.org/whl/cpu/torch/',timeout=12) as r:
            links=Links();links.feed(r.read().decode());return links.urls
    with urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=8) as r:
        return {v['digests']['sha256']:v['url'] for v in json.load(r)['urls'] if v['packagetype']=='bdist_wheel'}

def run():
    total=0
    for p in sorted(cache_dir.rglob('*.body'),key=lambda x:x.stat().st_size,reverse=True):
        stat=p.lstat()
        if not p.is_file() or p.is_symlink() or stat.st_nlink!=1 or stat.st_size<2_000_000 or not is_zipfile(p):continue
        with ZipFile(p) as z:
            dirs=[k for k in z.namelist() if k.endswith('.dist-info/METADATA')]
            if len(dirs)!=1:continue
            with z.open(dirs[0]) as f:meta=BytesParser().parse(f,headersonly=True)
        name=meta['Name'].lower().replace('_','-')
        if name not in allowed:continue
        try:
            files=public_files(name,meta['Version'])
            with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            url=files.get(digest)
            if not url or urlsplit(url).hostname not in {'download.pytorch.org','files.pythonhosted.org'}:continue
            with urlopen(Request(url,headers={'Range':'bytes=0-0'}),timeout=8) as r:
                if not (r.status==206 and r.headers.get('Content-Range')==f'bytes 0-0/{stat.st_size}'
                        or r.status==200 and int(r.headers.get('Content-Length','-1'))==stat.st_size):continue
        except (OSError,URLError,ValueError):
            continue
        if any(getattr(stat,k)!=getattr(p.lstat(),k) for k in ('st_dev','st_ino','st_size','st_mtime_ns')):continue
        with receipts.open('a') as f:
            print(json.dumps(dict(name=name,version=meta['Version'],url=url,sha256=digest,
                                  bytes=stat.st_size,cache=str(p))),file=f,flush=True);os.fsync(f.fileno())
        # CacheControl treats an absent body as a miss. Invalidate the paired response first.
        p.with_suffix('').unlink(missing_ok=True)
        p.unlink()
        total+=stat.st_size
    print('Evicted verified downloadable wheel bytes',total,flush=True)
if __name__=='__main__':run()
