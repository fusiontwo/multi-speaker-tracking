"""Read the released SMS-WSJ test filters from its split archive and resume at a saved gzip index."""
import argparse
from bisect import bisect_right
from collections import OrderedDict
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import sys
import tarfile

import numpy as np

from verify_audio_archive import fetch_range
from verify_sms_wsj_room_release import base, root, folder as reference, sha


def read(path):
    return json.loads(path.read_bytes())


def put(path, data):
    pending=path.with_suffix('.pending')
    pending.write_bytes(data)
    pending.replace(path)


class ArchiveParts(io.RawIOBase):
    """Retain compressed ranges across indexed_gzip back-seeks between neighboring tar headers."""
    mode='rb'

    def __init__(self, files, prefix, cache_blocks=8):
        self.files=files
        self.prefix=prefix
        self.boundaries=[0]
        for file in files:
            self.boundaries.append(self.boundaries[-1]+file['size'])
        self.position=0
        self.block_start=0
        self.block=prefix
        if cache_blocks<1:
            raise ValueError("At least one compressed block is required")
        self.cache_blocks=cache_blocks
        self.blocks=OrderedDict()
        self.remote_bytes=0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position=({0:0,1:self.position,2:self.boundaries[-1]}[whence]+offset)
        if self.position<0:
            raise ValueError('Negative compressed offset')
        return self.position

    def readinto(self, destination):
        if not len(destination) or self.position>=self.boundaries[-1]:
            return 0
        if self.position<len(self.prefix):
            data=self.prefix
            start=0
        else:
            if not self.block_start<=self.position<self.block_start+len(self.block):
                index=bisect_right(self.boundaries,self.position)-1
                file=self.files[index]
                local=self.position-self.boundaries[index]
                start=local//(4<<20)*(4<<20)
                if index==0:
                    start=max(start,len(self.prefix))
                end=min((local//(4<<20)+1)*(4<<20),file['size'])-1
                self.block_start=self.boundaries[index]+start
                if self.block_start in self.blocks:
                    self.block=self.blocks.pop(self.block_start)
                else:
                    self.block=fetch_range(file['links']['self'],file['size'],start,end)
                    self.remote_bytes+=len(self.block)
                self.blocks[self.block_start]=self.block
                if len(self.blocks)>self.cache_blocks:
                    self.blocks.popitem(last=False)
            data=self.block
            start=self.block_start
        offset=self.position-start
        n=min(len(data)-offset,len(destination))
        destination[:n]=memoryview(data)[offset:offset+n]
        self.position+=n
        return n


def coefficients(content):
    assert content[:4]==b'RIFF' and content[8:12]==b'WAVE' and int.from_bytes(content[4:8],'little')==len(content)-8
    chunks={}
    p=12
    while p+8<=len(content):
        key=content[p:p+4]
        length=int.from_bytes(content[p+4:p+8],'little')
        assert p+8+length<=len(content)
        chunks[key]=memoryview(content)[p+8:p+8+length]
        p+=8+length+(length%2)
    fmt=struct.unpack_from('<HHIIHH',chunks[b'fmt '])
    assert fmt==(3,6,8000,384000,48,64)
    values=np.frombuffer(chunks[b'data'],dtype='<f8')
    assert values.size==8192*6 and np.isfinite(values).all()
    return values


def verify_roster(markers, pilot, release):
    expected_rooms = (459,) if pilot else range(1332)
    expected = {f'{room:04d}-{source}.json' for room in expected_rooms for source in range(4)}
    files = {p.name for p in markers.glob('*.json')}
    assert files == expected
    h = hashlib.sha256()
    split = 'cv_dev93' if pilot else 'test_eval92'
    for name in sorted(files):
        room, source = map(int, Path(name).stem.split('-'))
        member = f'./{split}/{room}/h_{source}.wav'
        marker = read(markers/name)
        assert marker['member'] == member and marker['bytes'] == 393336
        for key in ('file_sha256','float64le_sha256'):
            assert re.fullmatch('[0-9a-f]{64}',marker[key])
        if pilot:
            assert marker['file_sha256'] == release['files'][member]['sha256']
        elif room == 0:
            assert marker['file_sha256'] == sha((markers.parent/f'author-h_{source}.wav').read_bytes())
        h.update(name.encode()+b' '+sha((markers/name).read_bytes()).encode()+b'\n')
    return h.hexdigest()


def scan(pilot):
    library=root/'env/sms-wsj-archive-py313'
    sys.path.insert(0,str(library))
    import indexed_gzip
    assert indexed_gzip.__version__=='1.10.3'
    release=read(base/'evidence/inputs/arraydps-sms-room-publisher.json')
    files=sorted(read(reference/'zenodo.json')['files'],key=lambda f:f['key'])
    assert [f['key'] for f in files]==['sms_wsj.tar.gz.part'+s for s in ('aa','ab','ac','ad','ae')]
    prefix=(reference/'archive-first-2097152.bin').read_bytes()
    assert sha(prefix)==release['prefix_sha256']
    out=root/'outputs'/('sms-wsj-rir-stream-pilot' if pilot else 'sms-wsj-rir-stream')
    out.mkdir(exist_ok=True)
    progress=out/'progress.json'
    index_path=out/'progress.gzidx'
    markers=out/'checksums'
    markers.mkdir(exist_ok=True)
    if not pilot:
        verified=read(root/'outputs/sms-wsj-rir-stream-pilot/completed.json')
        assert verified['files']==4 and verified['verified_resumption'] and verified['prefix_sha256']==sha(prefix)
    with (out/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (out/'completed.json').exists():
            final=read(out/'completed.json')
            assert final['prefix_sha256']==sha(prefix) and final['files']==(4 if pilot else 5328)
            digest = verify_roster(markers,pilot,release)
            if 'roster_sha256' in final:
                assert final['roster_sha256'] == digest
            else:
                final['roster_sha256'] = digest
                put(out/'completed.json',(json.dumps(final,indent=2)+'\n').encode())
            assert final['last_checkpoint_sha256'] == sha(progress.read_bytes())
            state = read(progress)
            assert state['index_sha256'] == sha((out/state['index_file']).read_bytes())
            print('Verified completed filter roster',final['files'],digest,flush=True)
            return
        remote=ArchiveParts(files,prefix)
        pointer={'offset':0,'visited':0}
        if progress.exists():
            pointer=read(progress)
            assert pointer['prefix_sha256']==sha(prefix)
            index_path=out/pointer['index_file']
        def opened():
            if pilot:
                # The calibration is completely contained in the preserved prefix. Cap reads there.
                raw=io.BytesIO(prefix)
            else:
                raw=io.BufferedReader(remote,buffer_size=1<<20)
            return indexed_gzip.IndexedGzipFile(fileobj=raw,spacing=1<<20 if pilot else 16<<20,
                                                readbuf_size=1<<16 if pilot else 1<<20,
                                                buffer_size=1<<16 if pilot else 1<<20,drop_handles=False)
        def snapshot(stream,offset,visited,name):
            nonlocal index_path
            # Two slots keep the previous index consistent until its successor is committed.
            new=out/('progress-b.gzidx' if index_path.name=='progress-a.gzidx' else 'progress-a.gzidx')
            stream.export_index(filename=str(new))
            meta=dict(offset=offset,visited=visited,last_member=name,index_file=new.name,
                      index_sha256=sha(new.read_bytes()),prefix_sha256=sha(prefix),parts=[(f['key'],f['checksum']) for f in files])
            put(progress,(json.dumps(meta,indent=2)+'\n').encode())
            index_path=new
        count=len(list(markers.glob('*.json')))
        wanted=4 if pilot else 5328
        with opened() as stream:
            if pointer['offset']:
                assert sha(index_path.read_bytes())==pointer['index_sha256']
                stream.import_index(filename=str(index_path))
                stream.seek(pointer['offset'])
            with tarfile.open(fileobj=stream,mode='r:') as tar:
                for member in tar:
                    pointer['visited']+=1
                    key=re.fullmatch(r'\./(cv_dev93|test_eval92)/(\d+)/h_([0-3])\.wav',member.name)
                    relevant=key and ((pilot and key[1]=='cv_dev93' and key[2]=='459') or (not pilot and key[1]=='test_eval92'))
                    if relevant:
                        assert member.isfile() and member.size==393336
                        raw=tar.extractfile(member).read()
                        values=coefficients(raw)
                        uid=int(key[2])
                        assert pilot or 0<=uid<1332
                        item=dict(member=member.name,file_sha256=sha(raw),float64le_sha256=sha(values.tobytes()),bytes=len(raw))
                        if pilot:
                            assert item['file_sha256']==release['files'][member.name]['sha256']
                        if not pilot and uid==0:
                            test=read(base/'evidence/inputs/arraydps-sms-room-test.json')
                            local=root/'outputs/arraydps-sms-rooms/test/single/test_eval92/0'/f'h_{key[3]}.wav'
                            received=local.read_bytes()
                            assert sha(received)==test['filters'][local.name]['file_sha256']
                            computed=coefficients(received)
                            item.update(local_float64le_sha256=sha(computed.tobytes()),exact=int(np.sum(values==computed)),
                                        max_difference=float(np.max(np.abs(values-computed))))
                            put(out/('author-'+local.name),raw)
                        path=markers/f'{uid:04d}-{key[3]}.json'
                        if path.exists():
                            assert item==read(path)
                        else:
                            put(path,(json.dumps(item,indent=2)+'\n').encode())
                            count+=1
                    if pointer['visited']%256==0 or (not pilot and pointer['visited'] in (16,64,128)) or (pilot and count==2) or count==wanted:
                        snapshot(stream,tar.offset,pointer['visited'],member.name)
                        print(pointer['visited'],member.name,count,remote.remote_bytes,flush=True)
                        if pilot and count==2 and not pointer['offset']:
                            break
                    if count==wanted:
                        break
        if count==wanted:
            final=dict(prefix_sha256=sha(prefix),files=count,roster_sha256=verify_roster(markers,pilot,release),
                       visited=pointer['visited'],verified_resumption=bool(pointer['offset']),
                       last_checkpoint_sha256=sha(progress.read_bytes()))
            put(out/'completed.json',(json.dumps(final,indent=2)+'\n').encode())
        elif not pilot or pointer['offset']:
            raise RuntimeError(f'Archive ended after {count}/{wanted} filters')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    scan(args.pilot)
