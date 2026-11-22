"""Verify test-only redistribution against every corresponding member of the publisher's archive."""
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import threading
import time

import requests

from evaluation.http_range_stream import RangeStream
from evaluation.io import digest
from scripts.acquire_librispeech460_local import HashingReader

OUT=Path('results/metrics/ramc_official_member_identity')
REPACK=Path('results/metrics/beyond_der_ramc_repack')
SIZE=15470673657
URLS=['https://www.openslr.org/resources/123/MagicData-RAMC.tar.gz',
      'https://openslr.trmal.net/resources/123/MagicData-RAMC.tar.gz',
      'https://openslr.magicdatatech.com/resources/123/MagicData-RAMC.tar.gz']


class OfficialArchive(RangeStream):
    def __init__(self):
        self.journal_lock=threading.Lock()
        super().__init__(URLS[0],connections=12,chunk_bytes=8*1024**2)

    def fetch(self,index):
        start=index*self.chunk_bytes;stop=min(start+self.chunk_bytes,self.length)-1
        expected=f'bytes {start}-{stop}/{SIZE}';latest=None
        for attempt in range(12):
            url=URLS[(index+attempt)%len(URLS)]
            try:
                with requests.get(url,headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'},
                                  timeout=(20,75),stream=True) as reply:
                    if reply.status_code==429:
                        time.sleep(min(90,max(1,int(reply.headers.get('Retry-After','10')))))
                    reply.raise_for_status()
                    if reply.status_code!=206 or reply.headers.get('Content-Range')!=expected:
                        raise ValueError('Publisher range disagrees')
                    body=reply.content
                if len(body)!=stop-start+1:raise ValueError('Incomplete publisher block')
                with self.journal_lock:
                    with (OUT/'network.jsonl').open('a') as f:
                        f.write(json.dumps(dict(index=index,source=url,offset=start,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))+'\n')
                return body
            except (OSError,ValueError,requests.RequestException) as e:
                latest=e;time.sleep(min(2**attempt,20))
        raise RuntimeError(f'All official mirrors failed for block {index}') from latest


def main():
    OUT.mkdir(exist_ok=True)
    guard=(OUT/'lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'complete.json').exists():return
    rep=json.loads((REPACK/'complete.json').read_text())
    expected={'.wav':rep['waveforms'],'.txt':rep['references']}
    if any(len(v)!=43 for v in expected.values()):raise ValueError('Incomplete pinned test redistribution')
    config=dict(publisher_listing='https://www.openslr.org/123/',urls=URLS,bytes=SIZE,repack_sha256=digest(REPACK/'complete.json'),
        code_sha256=digest(__file__),scope='Original full compressed archive, three official endpoints. Independently verify every original test speech and transcript member against the already scored pinned test-only archive.')
    p=OUT/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=config:raise ValueError('Changed archive registration')
    p.write_text(json.dumps(config,indent=2)+'\n')
    found={'.wav':{},'.txt':{}}
    with OfficialArchive() as stream:
        if stream.length!=SIZE:raise ValueError('Published archive size changed')
        reader=HashingReader(stream)
        with gzip.GzipFile(fileobj=reader) as gz:
            with tarfile.open(fileobj=gz,mode='r|',bufsize=512*1024) as tar:
                for member in tar:
                    path=Path(member.name);ext=path.suffix.lower();sid=path.stem
                    if not member.isfile() or ext not in expected or sid not in expected[ext]:continue
                    if path.parent.name.lower()!=ext[1:]:continue
                    h=hashlib.sha256();n=0
                    file=tar.extractfile(member)
                    while data:=file.read(1024**2):
                        h.update(data);n+=len(data)
                    if n!=member.size or h.hexdigest()!=expected[ext][sid]:raise ValueError('Official member differs: '+member.name)
                    if sid in found[ext]:raise ValueError('Duplicate original member')
                    found[ext][sid]=h.hexdigest()
                    save=OUT/(sid+ext+'.json');record=dict(member=member.name,bytes=n,sha256=h.hexdigest(),source_byte_cursor=reader.bytes)
                    if save.exists() and json.loads(save.read_text())['sha256']!=h.hexdigest():raise ValueError('Original source changed')
                    save.write_text(json.dumps(record,indent=2)+'\n')
                    print(ext,len(found[ext]),reader.bytes,sid,flush=True)
            while gz.read(1024**2):pass
        while reader.read(1024**2):pass
    if reader.bytes!=SIZE or found!=expected:raise ValueError('Missing original members')
    out=dict(archive_sha256=reader.sha.hexdigest(),archive_md5=reader.md5.hexdigest(),compressed_bytes=reader.bytes,
        gzip_crc_verified=True,original_audio_sha256=found['.wav'],original_transcript_sha256=found['.txt'],protocol_sha256=digest(p))
    tmp=OUT/'complete.tmp';tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(OUT/'complete.json')


if __name__=='__main__':main()
