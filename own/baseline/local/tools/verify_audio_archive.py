"""Stream a pinned corpus archive, check its published MD5, and attest original evaluation audio."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import islice
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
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
            params = ({'download':1,'range':f'{first}-{end}'} if stalled>=2 and len(endpoints)>1
                      else {'part':first,'bytes':end-first+1})
            with requests.get(endpoints[stalled%len(endpoints)],params=params,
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
        except (ValueError,OSError,requests.RequestException) as error:
            stalled=0 if len(received)>prior else stalled+1
            if stalled>=8:
                retryable=(isinstance(error,(requests.ConnectionError,requests.Timeout,requests.exceptions.ChunkedEncodingError))
                           or isinstance(error,requests.HTTPError) and error.response is not None
                           and error.response.status_code in (408,425,429,500,502,503,504))
                if url==SOURCES['rsl2019'][0] and os.getenv('RSL2019_RANGE_CACHE')=='1' and retryable:
                    print(f'RSL2019 range {first}-{end}: {type(error).__name__}; keeping the verified prefix and retrying.',flush=True)
                    time.sleep(min(300,30*stalled))
                    continue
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
        last=min(self.size,offset+self.block_bytes)-1
        if self.url==SOURCES['rsl2019'][0] and os.getenv('RSL2019_RANGE_CACHE')=='1':
            return cached_rsl_range(self.url,self.size,offset,last)
        return fetch_range(self.url,self.size,offset,last)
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


def cached_rsl_range(url,size,offset,last):
    """Share compressed input bytes between two independent raw-audio inference processes."""
    assert (url,size)==SOURCES['rsl2019'][:2] and 0<=offset<=last<size
    disk=ROOT/'staging/rsl2019-ranges'
    memory=Path('/dev/shm')/('official-rsl-ranges-'+str(os.getuid()))
    for folder in (disk,memory):
        folder.mkdir(mode=0o700,exist_ok=True)
        assert folder.is_dir() and not folder.is_symlink() and folder.stat().st_uid==os.getuid()
    name=f'{offset:012}-{last:012}'
    with (disk/(name+'.lock')).open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        for folder in (disk,memory):
            matches=list(folder.glob(name+'.*.bin'))
            if matches:
                path,=matches
                data=path.read_bytes()
                if len(data)!=last-offset+1 or hashlib.sha256(data).hexdigest()!=path.suffixes[-2][1:]:
                    raise ValueError(f'Corrupt RSL2019 archive block: {path}')
                return data
        data=fetch_range(url,size,offset,last)
        assert len(data)==last-offset+1
        # Retain the prefix across reboot. Share later blocks in memory only while other runs have headroom.
        avail_kib=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                           if line.startswith('MemAvailable:')))
        folder=None
        if last<3<<30 and shutil.disk_usage(disk).free>6<<30:
            folder=disk
        elif shutil.disk_usage(memory).free>5<<30 and avail_kib>14<<20:
            folder=memory
        if folder is not None:
            target=folder/(name+'.'+hashlib.sha256(data).hexdigest()+'.bin')
            pending=target.with_suffix('.pending')
            with pending.open('wb') as sink:
                sink.write(data)
            pending.replace(target)
        return data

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
