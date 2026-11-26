"""Preserve verified WHAM! test inputs across reboots and restore them from their SHA-256 manifest."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
live=root/'data/wham-test'
disk=root/'staging/wham-test-verified'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def transfer(source,dest,digest):
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as stream:
        temporary=Path(stream.name)
        try:
            with source.open('rb') as data:
                shutil.copyfileobj(data,stream)
            stream.flush()
            assert sha(temporary)==digest
            try:
                os.link(temporary,dest)
            except FileExistsError:
                assert sha(dest)==digest
        finally:
            temporary.unlink(missing_ok=True)


def sync(watch):
    manifest=live/'manifest.json'
    assert sha(manifest)==json.loads((base/'evidence/inputs/dicow-libri2-both-waveforms.json').read_bytes())['raw_wham_manifest_sha256']
    rows=json.loads(manifest.read_bytes())['files']
    assert len(rows)==len({r['file'] for r in rows})==3000
    disk.mkdir(exist_ok=True)
    checked={}
    with (disk/'.sync.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        last=None
        while True:
            recovered=saved=available=0
            for entry in rows:
                name=entry['file']
                assert Path(name).name==name
                a,b=live/name,disk/name
                if a.is_file() and not b.is_file():
                    transfer(a,b,entry['sha256'])
                    saved+=1
                elif b.is_file() and not a.is_file():
                    transfer(b,a,entry['sha256'])
                    recovered+=1
                if not (a.is_file() and b.is_file()):
                    continue
                for path in (a,b):
                    st=path.stat()
                    identity=(st.st_ino,st.st_size,st.st_mtime_ns)
                    if checked.get(path)!=identity:
                        assert sha(path)==entry['sha256']
                        checked[path]=identity
                available+=1
            if saved or recovered or available!=last:
                print(f'{available}/3000 verified on disk and in the live split, saved {saved}, restored {recovered}',flush=True)
            last=available
            if available==3000 or not watch:
                return
            time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch',action='store_true')
    sync(p.parse_args().watch)
