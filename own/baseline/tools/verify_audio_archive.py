"""Stream a pinned corpus archive, check its published MD5, and attest original evaluation audio."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
import requests

ROOT=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
SOURCES={
    'ami-sdm':('https://www.openslr.org/resources/16/Array1-01.tar.gz',7494038612,'af373de92fa407b1f55187d6f77dfafb'),
    'rsl2019':('https://zenodo.org/records/4925958/files/RSL2019.tar.gz',18450132997,'dd52ddd1fd51211cbe4919e9ecf7b401'),
}
def fetch_range(url,size,offset,last):
    received=bytearray()
    stalled=0
    endpoints=[url]
    if url==SOURCES['rsl2019'][0]:
        endpoints.append('https://zenodo.org/api/records/4925958/files/RSL2019.tar.gz/content')
    while offset+len(received)<=last:
        first=offset+len(received)
        end=min(last,first+(1<<20)-1) if stalled else last
        prior=len(received)
        try:
            with requests.get(endpoints[stalled%len(endpoints)],params={'part':first,'bytes':end-first+1},
                              headers={'Range':f'bytes={first}-{end}','Accept-Encoding':'identity'},
                              timeout=(20,120),stream=True) as res:
                res.raise_for_status()
                if res.status_code!=206 or res.headers.get('Content-Range')!=f'bytes {first}-{end}/{size}':
                    raise ValueError('invalid Range response')
                for chunk in res.iter_content(64<<10):
                    if len(received)+len(chunk)>end-offset+1:
                        del received[prior:]
                        raise ValueError('response exceeds requested Range')
                    received.extend(chunk)
                if len(received)!=end-offset+1:
                    raise IOError('incomplete Range response')
            stalled=0
        except (ValueError,OSError,requests.RequestException):
            stalled=0 if len(received)>prior else stalled+1
            if stalled>=8:
                raise
            time.sleep(min(20,1+stalled*2))
    return bytes(received)


class OrderedRanges(io.RawIOBase):
    def __init__(self,url,size,block_bytes=8<<20,workers=8):
        self.url,self.size=url,size
        self.block_bytes=block_bytes
        self.sha=hashlib.sha256()
        self.md5=hashlib.md5()
        self.pool=ThreadPoolExecutor(workers)
        self.offsets=iter(range(0,size,block_bytes))
        self.jobs=[self.pool.submit(self.fetch,offset) for offset in islice(self.offsets,workers)]
        self.pending=memoryview(b'')
    def fetch(self,offset):
        return fetch_range(self.url,self.size,offset,min(self.size,offset+self.block_bytes)-1)
    def readable(self):return True
    def readinto(self,dest):
        if not self.pending:
            if not self.jobs:return 0
            block=self.jobs.pop(0).result()
            offset=next(self.offsets,None)
            if offset is not None:self.jobs.append(self.pool.submit(self.fetch,offset))
            self.sha.update(block)
            self.md5.update(block)
            self.pending=memoryview(block)
        n=min(len(dest),len(self.pending))
        dest[:n]=self.pending[:n]
        self.pending=self.pending[n:]
        return n

def main():
    import soundfile as sf
    parser=argparse.ArgumentParser()
    parser.add_argument('corpus',choices=SOURCES)
    args=parser.parse_args()
    key=args.corpus
    url,size,want=SOURCES[key]
    out=ROOT/'data'/(key+'-origin')
    out.mkdir(exist_ok=True)
    ami={Path(r['file']).name:ROOT/'data/ami'/r['file'] for r in json.loads((ROOT/'data/ami/manifest.json').read_text()) if r['channel']=='sdm'}
    stream=OrderedRanges(url,size)
    rows=[]
    with io.BufferedReader(stream,1<<20) as buf:
        with tarfile.open(fileobj=buf,mode='r|gz') as archive:
            for m in archive:
                path=Path(m.name)
                if not m.isfile() or path.suffix.lower()!='.wav':continue
                if key=='ami-sdm' and path.name not in ami:continue
                if key=='rsl2019' and 'test_data' not in path.parts:continue
                content=archive.extractfile(m).read()
                row=dict(member=m.name,bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
                with sf.SoundFile(io.BytesIO(content)) as wav:
                    row.update(frames=wav.frames,channels=wav.channels,sample_rate=wav.samplerate)
                    if key=='ami-sdm':
                        with sf.SoundFile(ami[path.name]) as local:
                            assert (wav.frames,wav.channels,wav.samplerate)==(local.frames,local.channels,local.samplerate)
                            h=hashlib.sha256()
                            for x,y in zip(wav.blocks(blocksize=65536,dtype='int16'),local.blocks(blocksize=65536,dtype='int16')):
                                assert (x==y).all(),m.name
                                h.update(x.tobytes())
                            row['verified_pcm_sha256']=h.hexdigest()
                    else:
                        target=out/path.name
                        if target.exists():
                            assert hashlib.sha256(target.read_bytes()).hexdigest()==row['sha256']
                        else:
                            target.write_bytes(content)
                rows.append(row)
                print(len(rows),path.name,flush=True)
        while buf.read(1<<20):pass
    stream.pool.shutdown()
    assert stream.md5.hexdigest()==want
    assert len(rows)==len({r['member'] for r in rows})==(16 if key=='ami-sdm' else 80)
    (out/'manifest.json').write_text(json.dumps(dict(url=url,archive_bytes=size,archive_md5=want,
        archive_sha256=stream.sha.hexdigest(),files=rows),indent=2)+'\n')
    print('verified',stream.md5.hexdigest(),stream.sha.hexdigest())


if __name__=="__main__":
    main()
