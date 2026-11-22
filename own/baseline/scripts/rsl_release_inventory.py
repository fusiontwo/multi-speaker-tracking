"""Inventory the entire original RSL release and retain a small prespecified speech cohort."""
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

from evaluation.http_range_stream import RangeStream
from evaluation.io import digest
from scripts.acquire_librispeech460_local import HashingReader

URL = 'https://zenodo.org/api/records/4925958/files/RSL2019.tar.gz/content'
ROOT = Path('data_external/rsl2019')
OUT = Path('results/metrics/rsl_release_inventory')
SPEECH = re.compile(r'^RSL_(100|150)_(\d{1,3})_([FM]\d{3})_(\d+)\.wav$',re.I)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    plan = dict(url=URL,official_MD5='dd52ddd1fd51211cbe4919e9ecf7b401',
                bytes=18450132997,condition='Full archive inventory and per-member SHA256. A separate descriptive cohort retains original F001 utterance 16 wherever available, across distances and azimuths. Also retain README, manifests, and explicitly labelled evaluation files. These labels will be inspected before claiming an author test partition.',
                runner_sha256=digest(__file__))
    lock = OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text()) != plan:
        raise ValueError('Changed RSL audit protocol')
    lock.write_text(json.dumps(plan,indent=2)+'\n')
    done = OUT/'complete.json'
    if done.exists() and json.loads(done.read_text())['protocol_sha256'] == digest(lock):
        return
    n = kept = 0
    with RangeStream(URL,connections=6,chunk_bytes=4*1024**2) as stream:
        if stream.length != plan['bytes']:
            raise ValueError('RSL archive length differs from published metadata')
        reader = HashingReader(stream)
        journal = OUT/'members.jsonl.partial'
        with gzip.GzipFile(fileobj=reader) as gz, journal.open('w') as f:
            with tarfile.open(fileobj=gz,mode='r|',bufsize=512*1024) as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or '..' in path.parts:
                        raise ValueError('Unexpected archive path')
                    m = SPEECH.fullmatch(path.name)
                    marked = any(s.lower().startswith(('eval','test','challenge')) for s in path.parts)
                    keep = bool(m and m[3].upper() == 'F001' and int(m[4]) == 16)
                    keep |= marked or path.suffix.lower() in ('.txt','.csv','.md','.tsv','.json','.pdf')
                    body = tar.extractfile(member)
                    checksum = hashlib.sha256()
                    store = ROOT/path
                    sink = None
                    if keep:
                        store.parent.mkdir(parents=True,exist_ok=True)
                        sink = store.with_suffix(store.suffix+'.partial').open('wb')
                    try:
                        while block := body.read(1024**2):
                            checksum.update(block)
                            if sink:
                                sink.write(block)
                    finally:
                        if sink:
                            sink.close()
                    if keep:
                        temp = Path(sink.name)
                        if temp.stat().st_size != member.size or digest(temp) != checksum.hexdigest():
                            raise ValueError('Changed original RSL member')
                        temp.replace(store)
                        kept += 1
                    row = dict(path=path.as_posix(),bytes=member.size,sha256=checksum.hexdigest(),retained=keep,
                               explicit_evaluation_name=marked)
                    f.write(json.dumps(row)+'\n')
                    n += 1
                    if kept and (keep or n % 100 == 0):
                        f.flush()
                        print(n,kept,reader.bytes,path,flush=True)
            while gz.read(1024**2):
                pass
    if reader.bytes != plan['bytes'] or reader.md5.hexdigest() != plan['official_MD5']:
        raise ValueError('Incomplete original archive or incorrect published hash')
    journal.replace(OUT/'members.jsonl')
    done.write_text(json.dumps(dict(members=n,retained=kept,archive_sha256=reader.sha.hexdigest(),
        official_md5=reader.md5.hexdigest(),bytes=reader.bytes,protocol_sha256=digest(lock),
        inventory_sha256=digest(OUT/'members.jsonl')),indent=2)+'\n')


if __name__ == '__main__':
    main()
