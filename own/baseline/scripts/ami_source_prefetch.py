"""Fetch missing original AMI microphone bytes for paired scoring, bounded to the test roster."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shutil

from evaluation.io import digest
from scripts.ami_ordered_ranges import REFERENCE,download
from scripts.serial_experiments import save

CACHE=Path('/dev/shm/multispeaker_ami_original')
RESULT=Path('results/metrics/beyond_der_ami_eda')


def cached_input(ref):
    d=json.loads(ref.read_text())
    CACHE.mkdir(exist_ok=True)
    filename=ref.parent.parent.name+'.'+ref.parent.name+'.wav'
    target=CACHE/filename
    with (CACHE/(filename+'.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if target.exists():
            if digest(target)!=d['input_sha256']:raise ValueError('Corrupt original source cache')
        else:
            if shutil.disk_usage(CACHE).free<5*2**30:raise OSError('Shared memory reserve insufficient')
            tmp=target.with_suffix('.receiving')
            download(d['input_url'],tmp,ref);tmp.replace(target)
    return target


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--release-completed',action='store_true')
    if parser.parse_args().release_completed:
        result=RESULT/'all/summary.json'
        completed=json.loads(result.read_text())['receipts']
        if len(completed)!=32:raise ValueError('Expected all 16 paired original meetings')
        proof=Path('results/logs/ami_source_transport/released_cache.json')
        released=json.loads(proof.read_text())['files'] if proof.exists() else {}
        for key,sha in completed.items():
            meeting,channel=key.split('/')
            r=RESULT/key/'complete.json'
            ref=REFERENCE/key/'complete.json'
            if digest(r)!=sha or json.loads(r.read_text())['inputs']['ta_receipt']!=digest(ref):
                raise ValueError('Different original paired inference')
            wav=CACHE/(meeting+'.'+channel+'.wav')
            with (CACHE/(wav.name+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if wav.is_file():
                    expected=json.loads(ref.read_text())['input_sha256']
                    if digest(wav)!=expected:raise ValueError('Refusing to release unverified cache')
                    released[wav.name]=dict(sha256=expected,bytes=wav.stat().st_size)
                    save(proof,dict(files=released,completed_sha256=digest(result)))
                    wav.unlink()
        return
    refs=sorted(REFERENCE.glob('*/*/complete.json'))
    if len(refs)!=32:raise ValueError('Expected 16 paired original meetings')
    todo=[r for r in refs if not (RESULT/r.relative_to(REFERENCE)).exists()]
    if sum(json.loads(p.read_text())['samples']*2 for p in todo)>int(2.5*2**30):
        raise ValueError('Unexpected test-audio size')
    with ThreadPoolExecutor(2) as pool:
        for r in pool.map(cached_input,todo):print(r.name,flush=True)


if __name__=='__main__':
    main()
