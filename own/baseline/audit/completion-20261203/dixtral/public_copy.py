"""Recover the pinned, public Dixtral release separately from the unmounted recording archive."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=(ROOT/'.artifacts').resolve()
record=json.loads((HERE.parent/'resources/public-weight-transfer.json').read_bytes())
folder=ART/'outputs/dixtral-asr-torch210-nsf-primary'/'public-model-copy'
folder.mkdir(exist_ok=True)
src=ART/'models/dixtral'
names={v['name'] for v in record['shards']}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def mounted_shard(row):
    path=Path(row['destination'])
    if not path.is_file() or not os.path.ismount(record['volume']):
        return None
    result=subprocess.run(['findmnt','-n','-o','UUID','--mountpoint',record['volume']],
                          capture_output=True,text=True,check=True)
    if result.stdout.strip().upper()!='1897C4D00B061E53':
        raise ValueError('The archive mount has a different filesystem UUID')
    if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
        raise ValueError('The previously archived shard differs from the signed public release')
    return path


def fetch(row):
    name=row['name']
    destination=folder/name
    if destination.exists():
        assert destination.stat().st_size==row['bytes'] and sha(destination)==row['sha256']
        return 'archive' if destination.is_symlink() else 'local'
    url='https://huggingface.co/BUT-FIT/Dixtral_QA/resolve/'+record['revision']+'/'+name
    part=folder/(name+'.part')
    retries=0
    while not part.exists() or part.stat().st_size<row['bytes']:
        recovered=mounted_shard(row)
        if recovered:
            if destination.is_symlink():
                assert destination.readlink()==recovered
            else:
                destination.symlink_to(recovered)
            return 'archive'
        offset=part.stat().st_size if part.exists() else 0
        if shutil.disk_usage(folder).free <= 43_500_000_000+row['bytes']-offset:
            time.sleep(20)
            continue
        try:
            req=urllib.request.Request(url+'?download=true&start='+str(offset),headers={'Range':f'bytes={offset}-'})
            with urllib.request.urlopen(req,timeout=40) as response:
                if response.status==206:
                    assert response.headers['Content-Range']==f"bytes {offset}-{row['bytes']-1}/{row['bytes']}"
                else:
                    assert response.status==200 and offset==0
                with part.open('ab') as out:
                    pending_offset=offset
                    while block:=response.read(2**20):
                        if shutil.disk_usage(folder).free<=43_500_000_000:
                            raise SystemExit(75)
                        out.write(block)
                        if out.tell()-pending_offset>=32*2**20:
                            out.flush()
                            os.fsync(out.fileno())
                            os.posix_fadvise(out.fileno(),pending_offset,out.tell()-pending_offset,os.POSIX_FADV_DONTNEED)
                            pending_offset=out.tell()
                    out.flush()
                    os.fsync(out.fileno())
        except OSError as err:
            retries+=1
            print('transport',type(err).__name__,'attempt',retries,flush=True)
            if retries>=5: raise
            time.sleep(5)
    assert part.stat().st_size==row['bytes'] and sha(part)==row['sha256']
    part.replace(destination)
    print('verified',name,row['bytes'],flush=True)
    return 'local'


for path in src.iterdir():
    if path.name not in names and path.is_file():
        target=folder/path.name
        if target.is_symlink():
            assert target.readlink()==path
            t=target.with_name(target.name+'.link')
            os.link(path,t)
            t.replace(target)
        elif not target.exists():
            os.link(path,target)
        assert target.samefile(path)
locations={row['name']:fetch(row) for row in record['shards']}
result=dict(revision=record['revision'],source=record['source'],folder=str(folder),
            weights={r['name']:r['sha256'] for r in record['shards']},locations=locations,
            ntfs_read='archive' in locations.values())
pending=HERE/'public-copy.pending'
pending.write_text(json.dumps(result,indent=1)+'\n')
pending.replace(HERE/'public-copy.json')
