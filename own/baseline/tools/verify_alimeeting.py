"""Stream the publisher's AliMeeting test archive and verify local lossless recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes.util import find_library
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time

import requests
import soundfile as sf

URL='https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/Test_Ali.tar.gz'
SIZE=9555497666
CRC=6026635572991813033
SHA256='42407625b774a44fe34f2f25ca99116f090bec901f5ab81196b89f683a8b7bfa'
BLOCK=8<<20


def fetch(offset):
    last=min(offset+BLOCK,SIZE)-1
    for attempt in range(4):
        try:
            with requests.get(URL,params={'part':str(offset)},headers={'Range':f'bytes={offset}-{last}'},timeout=(15,150)) as res:
                if res.status_code!=206 or res.headers.get('Content-Range')!=f'bytes {offset}-{last}/{SIZE}':
                    raise ValueError('inconsistent archive response')
                data=res.content
                if len(data)!=last+1-offset:
                    raise ValueError('short body')
                return data
        except (requests.RequestException,ValueError):
            if attempt==3:raise
            time.sleep(1+attempt)


class Ranges(io.RawIOBase):
    def __init__(self):
        self.pool=ThreadPoolExecutor(12)
        self.offsets=iter(range(0,SIZE,BLOCK))
        self.jobs=[self.pool.submit(fetch,next(self.offsets)) for _ in range(12)]
        self.buffer=memoryview(b'')
        self.sha=hashlib.sha256()
        lib=ctypes.CDLL(find_library('lzma'))
        self.crc_func=lib.lzma_crc64
        self.crc_func.restype=ctypes.c_uint64
        self.crc_func.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_uint64]
        self.crc=0

    def readable(self):return True

    def readinto(self,target):
        if not self.buffer:
            if not self.jobs:return 0
            data=self.jobs.pop(0).result()
            offset=next(self.offsets,None)
            if offset is not None:self.jobs.append(self.pool.submit(fetch,offset))
            self.sha.update(data)
            self.crc=self.crc_func(data,len(data),self.crc)
            self.buffer=memoryview(data)
        size=min(len(target),len(self.buffer))
        target[:size]=self.buffer[:size]
        self.buffer=self.buffer[size:]
        return size


def pcm_hash(path, channel=None):
    h=hashlib.sha256()
    with sf.SoundFile(path) as audio:
        assert audio.samplerate==16000 and audio.subtype=='PCM_16'
        for block in audio.blocks(blocksize=65536,dtype='int16',always_2d=True):
            if channel is not None: block=block[:,channel]
            h.update(block.astype('<i2',copy=False).tobytes())
        return {'pcm_sha256':h.hexdigest(),'frames':audio.frames,'channels':audio.channels if channel is None else 1}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw_flac',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--annotations-only',action='store_true')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    ranges=Ranges()
    verified=[]
    labels=[]
    with io.BufferedReader(ranges,1<<20) as archive_stream:
        with tarfile.open(fileobj=archive_stream,mode='r|gz') as archive:
            for member in archive:
                p=Path(member.name)
                if not member.isfile():continue
                if p.suffix.lower()=='.textgrid':
                    kind='far' if 'Test_Ali_far' in p.parts else 'near'
                    target=args.out/'TextGrid'/kind/p.name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    data=archive.extractfile(member).read()
                    if target.exists():
                        assert target.read_bytes()==data
                    else:
                        target.write_bytes(data)
                    labels.append(dict(member=member.name,file=str(target.relative_to(args.out)),sha256=hashlib.sha256(data).hexdigest()))
                    print('annotation',member.name,flush=True)
                if args.annotations_only or p.suffix.lower()!='.wav':continue
                condition='near' if '_N_SPK' in p.stem else 'far'
                dest=args.raw_flac/condition/(p.stem+'.flac')
                with tempfile.TemporaryFile() as fp:
                    source=archive.extractfile(member)
                    src_hash=hashlib.sha256()
                    for block in iter(lambda:source.read(1<<20),b''):
                        fp.write(block)
                        src_hash.update(block)
                    fp.seek(0)
                    pcm=pcm_hash(fp)
                    fp.seek(0)
                    selected=pcm_hash(fp,0) if condition=='far' else pcm
                    if not dest.exists():
                        fp.seek(0)
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        with sf.SoundFile(fp) as multi, sf.SoundFile(dest,mode='w',samplerate=16000,channels=1,subtype='PCM_16') as mono:
                            for block in multi.blocks(blocksize=65536,dtype='int16',always_2d=True):
                                mono.write(block[:,0])
                    if selected!=pcm_hash(dest):
                        raise ValueError(f'Mono PCM differs from official {condition} channel: {p.name}')
                    if condition=='far':
                        fp.seek(0)
                        mean_dir=args.out/'far_mean'
                        mean_dir.mkdir(exist_ok=True)
                        with sf.SoundFile(fp) as multi, sf.SoundFile(mean_dir/dest.name,mode='w',samplerate=16000,channels=1,subtype='PCM_24') as mono:
                            assert multi.channels==8
                            for block in multi.blocks(blocksize=65536,dtype='float32',always_2d=True):
                                mono.write(block.mean(axis=1))
                link=args.out/condition/dest.name
                link.parent.mkdir(exist_ok=True)
                if not link.exists():link.symlink_to(dest.resolve())
                verified.append(dict(member=member.name,file=str(link.relative_to(args.out)),
                                     original_wav_sha256=src_hash.hexdigest(),selected_pcm_sha256=selected['pcm_sha256'],**pcm))
                print(len(verified),member.name,flush=True)
        while archive_stream.read(1<<20):pass
    assert ranges.crc==CRC and ranges.sha.hexdigest()==SHA256
    assert len([r for r in labels if '/far/' in r['file']])==20
    (args.out/'annotations.json').write_text(json.dumps(dict(url=URL,archive_sha256=SHA256,files=labels),indent=2)+'\n')
    if not args.annotations_only:
        assert len(verified)==80 and sum(x['channels']==8 for x in verified)==20
        (args.out/'manifest.json').write_text(json.dumps(dict(url=URL,archive_sha256=SHA256,
                crc64_ecma=CRC,files=verified),indent=2)+'\n')
