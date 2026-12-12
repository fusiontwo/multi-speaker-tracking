"""Durable, strictly ordered receipts for the two registered native Dixtral replay cohorts."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write(path,value):
    path=Path(path)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,prefix='.'+path.name+'-',delete=False) as stream:
        try:
            json.dump(value,stream,ensure_ascii=False,allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            pending=Path(stream.name)
        except BaseException:
            Path(stream.name).unlink(missing_ok=True)
            raise
    try:
        os.replace(pending,path)
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        pending.unlink(missing_ok=True)


class Batches:
    def __init__(self,folder,binding,roster):
        self.folder=Path(folder)
        self.folder.mkdir(exist_ok=True)
        self.binding=digest(binding)
        self.roster=roster
        self.index=0
        paths=sorted(self.folder.glob('batch-*.json'))
        if len(paths)>len(roster) or any(p.name!=self.path(i).name for i,p in enumerate(paths)):
            raise ValueError('Gap or foreign batch in native generation cache')

    def path(self,i):
        return self.folder/f'batch-{i:03d}.json'

    def resolve(self,owners,inputs,live_before,native,restore):
        i=self.index
        if i>=len(self.roster) or owners!=self.roster[i]:
            raise ValueError('Native generation order differs from frozen batch roster')
        req=dict(index=i,binding=self.binding,owners=owners,inputs=digest(inputs),rng_before=digest(live_before))
        path=self.path(i)
        if path.exists():
            envelope=json.loads(path.read_bytes())
            record=envelope['record']
            if digest(record)!=envelope['sha256'] or record['request']!=req:
                raise ValueError('Invalid native generation receipt or input/RNG changed')
            result=restore(record['token_ids'],record['rng_after'])
            origin='verified-cache'
        else:
            result,ids,after=native()
            if not isinstance(ids,list) or len(ids)!=len(owners) or any(not r or not all(type(x) is int for x in r) for r in ids):
                raise ValueError('Invalid native output shape or noninteger tokens')
            if len({len(r) for r in ids})!=1:
                raise ValueError('Ragged native token tensor')
            record=dict(request=req,token_ids=ids,rng_after=after)
            write(path,dict(sha256=digest(record),record=record))
            origin='native'
        self.index+=1
        return result,dict(index=i,origin=origin,receipt_sha256=digest(record))
