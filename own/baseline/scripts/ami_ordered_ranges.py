"""Stream one original AMI microphone in validated byte ranges and check its earlier full-file SHA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts.serial_experiments import save

REFERENCE=Path('results/metrics/beyond_der_ami')
LOG=Path('results/logs/ami_source_transport')


def download(url,dest,reference):
    expected=json.loads(reference.read_text())['input_sha256']
    def part(a,b):
        with requests.Session() as client:
            client.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
            with client.get(url,params={'byte_start':a,'byte_end':b},headers={'Range':f'bytes={a}-{b}'},stream=True,timeout=(15,75)) as res:
                res.raise_for_status()
                actual=res.headers.get('Content-Range','')
                if res.status_code!=206 or not actual.startswith(f'bytes {a}-{b}/'):
                    raise ValueError('Unexpected range response')
                n=int(actual.split('/')[-1])
                data=res.raw.read(b-a+2,decode_content=False)
                if len(data)!=b-a+1:raise ValueError('Truncated HTTP range')
                return data,n
    start=time.perf_counter()
    _,length=part(0,0)
    block=2**20
    existing=dest.stat().st_size if dest.is_file() else 0
    offset=min(existing//block*block,length) if existing!=length else length
    if existing>length:offset=0
    chunks=[(a,min(a+block,length)-1) for a in range(offset,length,block)]
    sha=hashlib.sha256()
    with ThreadPoolExecutor(6) as pool,dest.open('r+b' if dest.exists() else 'w+b') as f:
        f.truncate(offset)
        while f.tell()<offset:
            sha.update(f.read(min(block,offset-f.tell())))
        # At most six small responses wait in memory, independent of recording length.
        pending={i:pool.submit(part,*rng) for i,rng in enumerate(chunks[:6])}
        for i in range(len(chunks)):
            data,total=pending.pop(i).result()
            if total!=length:raise ValueError('Original length changed')
            f.write(data);sha.update(data)
            j=i+6
            if j<len(chunks):pending[j]=pool.submit(part,*chunks[j])
    if dest.stat().st_size!=length or sha.hexdigest()!=expected:
        dest.unlink()
        raise ValueError('Different original AMI waveform bytes')
    LOG.mkdir(parents=True,exist_ok=True)
    save(LOG/(reference.parent.parent.name+'_'+reference.parent.name+'.json'),dict(bytes=length,sha256=expected,
        chunks=len(chunks),resumed_prefix_bytes=offset,seconds=time.perf_counter()-start,uri=url,transport='Ordered original validated HTTP 206 responses; all bytes match the earlier full GET.'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('meeting');parser.add_argument('channel');a=parser.parse_args()
    cp=REFERENCE/a.meeting/a.channel/'complete.json'
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='ami_transport_check_') as d:
        download(json.loads(cp.read_text())['input_url'],Path(d)/'source.wav',cp)


if __name__=='__main__':
    main()
