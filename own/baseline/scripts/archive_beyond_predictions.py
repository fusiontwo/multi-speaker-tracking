"""Store each finished diarization prediction as an independently readable gzip member."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

from common.file_hash import sha256_file


def open_predictions(directory):
    path = directory / 'predictions.jsonl'
    return path.open('rb') if path.is_file() else gzip.open(directory / 'predictions.jsonl.gz', 'rb')


def verified_restore(directory, destination):
    """Restore either gzip layout and verify every decoded byte against the original score."""
    score_path = directory / 'score.json'
    score = json.loads(score_path.read_text())
    compressed = directory / 'predictions.jsonl.gz'
    receipt = directory / 'archive.json'
    if receipt.exists():
        recorded = json.loads(receipt.read_text())
        if (sha256_file(compressed) != recorded['compressed_sha256']
                or recorded['source_sha256'] != score['predictions_sha256']
                or sha256_file(score_path) != recorded['score_sha256']):
            raise ValueError('Compressed evidence differs from the archive receipt')
    with gzip.open(compressed, 'rb') as source, tempfile.NamedTemporaryFile(dir=destination.parent) as output:
        count = 0
        found = set()
        digest = hashlib.sha256()
        for line in source:
            sid = json.loads(line)['session']
            if sid in found:
                raise ValueError(f'Repeated recording {sid}')
            found.add(sid)
            digest.update(line)
            count += output.write(line)
        output.flush()
        if (found != set(score['sessions']) or len(found) != score.get('recordings', len(score['sessions']))
                or digest.hexdigest() != score['predictions_sha256']
                or sha256_file(output.name) != score['predictions_sha256']):
            raise ValueError('Decoded predictions differ from the scored original')
        os.link(output.name, destination)
    return dict(recordings=len(found), restored_bytes=count, raw_sha256=digest.hexdigest(),
                compressed_sha256=sha256_file(compressed), score_sha256=sha256_file(score_path))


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
    p.add_argument('--restore-to', type=Path, help='Publish a verified uncompressed copy at a new path')
    args = p.parse_args()
    proof = verified_restore(args.directory, args.restore_to) if args.restore_to else archive(args.directory)
    print({k:v for k,v in proof.items() if k!='members'})
