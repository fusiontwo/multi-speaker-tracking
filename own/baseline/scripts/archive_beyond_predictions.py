"""Store each finished diarization prediction as an independently readable gzip member."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

from common.file_hash import sha256_file


def archive(directory):
    source = directory/'predictions.jsonl'
    result = directory/'score.json'
    score = json.loads(result.read_text())
    zipped = source.with_suffix('.jsonl.gz')
    receipt = directory/'archive.json'
    if receipt.exists() or zipped.exists():
        raise FileExistsError(f'Prediction archive already exists in {directory}')
    index = {}
    original = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=directory) as temp, source.open('rb') as raw:
        for row in raw:
            sid = json.loads(row)['session']
            if sid in index:
                raise ValueError(f'Duplicate recording: {sid}')
            start = temp.tell()
            with gzip.GzipFile(filename='', mode='wb', compresslevel=5, fileobj=temp, mtime=0) as gz:
                gz.write(row)
            index[sid] = [start,temp.tell()-start]
            original.update(row)
        temp.flush()
        if set(index)!=set(score['sessions']) or len(index)!=score['recordings'] or original.hexdigest()!=score['predictions_sha256']:
            raise ValueError('Raw archive differs from the scored recordings')
        with gzip.open(temp.name,'rb') as check:
            if hashlib.file_digest(check,'sha256').hexdigest()!=original.hexdigest():
                raise ValueError('Failed complete gzip round trip')
        os.link(temp.name,zipped)
    data = dict(recordings=len(index),source_bytes=source.stat().st_size,source_sha256=original.hexdigest(),
                compressed_bytes=zipped.stat().st_size,compressed_sha256=sha256_file(zipped),
                score_sha256=sha256_file(result),members=index)
    with receipt.open('x') as file:
        json.dump(data,file,indent=2)
        file.write('\n')
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    proof=archive(p.parse_args().directory)
    print({k:v for k,v in proof.items() if k!='members'})
