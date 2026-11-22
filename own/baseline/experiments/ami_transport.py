"""Bounded, lossless prefetch of original AMI WAV files for the unchanged scoring runner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import tempfile
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from experiments import beyond_der_ami as runner
from evaluation.io import digest


def main():
    import sys
    p=argparse.ArgumentParser()
    p.add_argument('--handover-pid',type=int)
    a=p.parse_args()
    fetch=runner.fetch_audio
    cfg=json.loads((runner.OUT/'protocol.json').read_text())
    pairs=[(n,ch) for n in sorted(cfg['meetings']) for ch in cfg['config']['inputs']
           if not (runner.OUT/n/ch/'complete.json').exists()]
    receipt=runner.OUT/'transport.json'
    fixed=dict(source='Original unmodified Edinburgh full WAV GET, identical header/UEM/hash checks and standard inference runner',
               protocol_sha256=digest(runner.OUT/'protocol.json'),transport_sha256=digest(__file__),
               method='At most 4 concurrent transfers; prefetch and scorer share only original verified WAV bytes.')
    receipt.write_text(json.dumps(fixed,indent=2)+'\n')
    if not pairs:return
    with tempfile.TemporaryDirectory(dir=runner.OUT,prefix='prefetch_') as scratch,ThreadPoolExecutor(4) as pool:
        staged={}
        def download(key):
            path=Path(scratch)/('_'.join(key)+'.wav')
            with requests.Session() as client:
                client.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
                for i in range(4):
                    try:return fetch(client,*key,path)
                    except (requests.RequestException,IOError):
                        if i==3:raise
                        time.sleep(2**i)
        def schedule():
            for key in pairs:
                if len(staged)>=4:break
                if key not in staged and not (runner.OUT/key[0]/key[1]/'complete.json').exists():
                    staged[key]=pool.submit(download,key)
        schedule()
        if a.handover_pid:
            # Wait for real data before switching transport. Completed scoring receipts remain valid.
            staged[pairs[0]].result()
            proc=Path('/proc')/str(a.handover_pid)/'cmdline'
            if proc.exists():
                if proc.read_bytes().split(b'\0')[-2:]!=[b'experiments.beyond_der_ami',b'']:
                    raise RuntimeError('Original AMI worker command does not match')
                os.kill(a.handover_pid,signal.SIGINT)
                for _ in range(100):
                    if not proc.exists() or not proc.read_bytes():break
                    time.sleep(.2)
                else:raise RuntimeError('Original worker is still active')
        def staged_fetch(client,name,channel,tmp):
            for key in list(staged):
                if (runner.OUT/key[0]/key[1]/'complete.json').exists():
                    old=staged.pop(key).result()[0]
                    if Path(scratch) in old.parents:old.unlink(missing_ok=True)
            schedule()
            key=(name,channel)
            if key not in staged:staged[key]=pool.submit(download,key)
            path,url=staged.pop(key).result()
            if Path(scratch) in path.parents:path.replace(tmp);path=tmp
            return path,url
        runner.fetch_audio=staged_fetch
        sys.argv=[sys.argv[0],'--device','cuda']
        runner.main()


if __name__=='__main__':
    main()
