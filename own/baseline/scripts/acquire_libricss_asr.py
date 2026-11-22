"""Download the exact original LibriCSS AM/LM archive into a volatile cache."""
import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import time
import zipfile

import requests
from evaluation.io import digest

URL='https://drive.google.com/uc?export=download&id=1Xon9jS2vEDOcwYAMrN2XAMrL-7PE2qXj'


class Confirmation(HTMLParser):
    def __init__(self):
        super().__init__();self.action=None;self.inputs={}
    def handle_starttag(self,tag,attrs):
        values=dict(attrs)
        if tag=='form':self.action=values.get('action')
        if tag=='input' and values.get('name'):
            self.inputs[values['name']]=values.get('value','')


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',default='/dev/shm/multispeaker_libricss_asr')
    p.add_argument('--receipt',default='results/logs/libricss_original_asr_acquisition.json');a=p.parse_args()
    out=Path(a.destination);out.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    session=requests.Session();r=session.get(URL,stream=True,timeout=60);r.raise_for_status()
    if 'text/html' in r.headers.get('Content-Type',''):
        parser=Confirmation();parser.feed(r.text);r.close()
        if not parser.action or not parser.action.startswith('https://drive.usercontent.google.com/'):
            raise ValueError('Unexpected public-download confirmation; no authentication fallback')
        r=session.get(parser.action,params=parser.inputs,stream=True,timeout=60);r.raise_for_status()
    if 'text/' in r.headers.get('Content-Type',''):
        raise RuntimeError('Expected original ZIP, got an HTML response')
    length=int(r.headers['Content-Length'])
    if shutil.disk_usage(out).free<length*3: raise OSError('Insufficient room for archive and extraction')
    archive=out/'libri_AM.zip';h=hashlib.sha256();count=0;last=0
    with archive.open('xb') as stream:
        for part in r.iter_content(4*1024*1024):
            stream.write(part);h.update(part);count+=len(part)
            if count-last>=128*1024*1024:
                print(json.dumps(dict(downloaded=count,total=length)),flush=True);last=count
    r.close()
    if count!=length: raise RuntimeError('Incomplete original archive')
    with zipfile.ZipFile(archive) as source:
        size=sum(x.file_size for x in source.infolist())
        if size>shutil.disk_usage(out).free: raise OSError('Insufficient room for verified extraction')
        for member in source.infolist():
            path=(out/member.filename).resolve()
            if not path.is_relative_to(out.resolve()): raise ValueError('Unsafe archive path')
            if (member.external_attr>>16)&0o170000==0o120000: raise ValueError('Archive symlink not accepted')
        source.extractall(out)
    files={str(path.relative_to(out)):dict(bytes=path.stat().st_size,sha256=digest(path))
        for path in sorted((out/'AM').rglob('*')) if path.is_file()}
    if not files: raise RuntimeError('Original AM directory missing')
    result=dict(status='downloaded_original_libricss_AM_LM_archive',created_utc=datetime.now(timezone.utc).isoformat(),
        url=URL,author_source='vendor/libricss_official/install.sh',author_source_sha256=digest('vendor/libricss_official/install.sh'),
        archive=str(archive),bytes=count,sha256=h.hexdigest(),extracted_bytes=size,files=files,
        cache=str(out),volatile=True,seconds=time.perf_counter()-begin,
        note='Exact author archive; not ESPnet or Whisper replacement. Volatile cache must be reacquired after reboot.')
    Path(a.receipt).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','bytes','extracted_bytes','seconds']}),flush=True)


if __name__=='__main__':main()
