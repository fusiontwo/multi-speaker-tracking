"""Verify the full WHAM! test split against S3's ZIP directory, storing lossless decoded audio."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import time
import zlib

import numpy as np
import requests
import soundfile as sf
from remotezip import RemoteZip

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
out=root/'data/wham-test'
url='https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip'
out.mkdir(exist_ok=True)
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--pilot',action='store_true')
args=p.parse_args()
guard=(out/'.restore.lock').open('a')
fcntl.flock(guard,fcntl.LOCK_EX)
manifest=out/'manifest.json'
saved={}
if manifest.is_file():
    previous=json.loads(manifest.read_bytes())
    assert previous['url']==url and len(previous['files'])==3000
    saved={row['member']:row for row in previous['files']}
    assert len(saved)==3000
    expected=Path(__file__).resolve().parents[1]/'evidence/inputs/dicow-libri2-both-waveforms.json'
    if expected.is_file():
        assert hashlib.sha256(manifest.read_bytes()).hexdigest()==json.loads(expected.read_bytes())['raw_wham_manifest_sha256']
with RemoteZip(url,initial_buffer_size=6<<20,support_suffix_range=False,timeout=60) as archive:
    entries=sorted([i for i in archive.infolist() if i.filename.startswith('wham_noise/tt/') and i.filename.endswith('.wav')],key=lambda x:x.header_offset)
assert len(entries)==len({e.filename for e in entries})==3000
groups=[]
for entry in entries:
    if not groups or entry.header_offset-groups[-1][0].header_offset>12_000_000:
        groups.append([])
    groups[-1].append(entry)

def fetch(part):
    present={}
    for entry in part:
        row=saved.get(entry.filename)
        if row is not None:
            assert row['archive_crc32']==f'{entry.CRC:08x}'
            target=out/row['file']
            if target.is_file():
                assert hashlib.sha256(target.read_bytes()).hexdigest()==row['sha256']
                present[entry.filename]=row
    if len(present)==len(part):
        return [present[e.filename] for e in part]
    first=part[0].header_offset
    end=part[-1].header_offset+part[-1].compress_size+4095
    for attempt in range(5):
        try:
            resp=requests.get(url,headers={'Range':f'bytes={first}-{end}'},timeout=(20,90))
            assert resp.status_code==206 and resp.headers['Content-Range'].startswith(f'bytes {first}-{end}/')
            blob=resp.content
            assert len(blob)==end-first+1
            break
        except (requests.RequestException,AssertionError):
            if attempt==4:raise
            time.sleep(2**attempt)
    rows=[]
    for e in part:
        if e.filename in present:
            rows.append(present[e.filename])
            continue
        index=e.header_offset-first
        assert blob[index:index+4]==b'PK\x03\x04' and e.compress_type==8
        namelen,extlen=struct.unpack_from('<HH',blob,index+26)
        assert blob[index+30:index+30+namelen].decode()==e.filename
        pos=index+30+namelen+extlen
        data=zlib.decompress(blob[pos:pos+e.compress_size],-15)
        assert len(data)==e.file_size and zlib.crc32(data)==e.CRC
        audio,rate=sf.read(io.BytesIO(data),dtype='float32',always_2d=True)
        assert rate==16000 and audio.shape[1]==2
        stem=Path(e.filename).stem
        target=out/(stem+'.flac')
        with tempfile.TemporaryDirectory(dir=out) as work:
            for bits in (16,24):
                scaled=audio*(2**(bits-1))
                if np.array_equal(scaled,np.rint(scaled)) and np.max(audio)<1 and np.min(audio)>=-1:
                    sf.write(Path(work)/target.name,audio,rate,subtype='PCM_'+str(bits))
                    break
            else:
                target=out/(stem+'.wav')
                (Path(work)/target.name).write_bytes(data)
            staged=Path(work)/target.name
            restored,rate2=sf.read(staged,dtype='float32',always_2d=True)
            assert rate==rate2 and np.array_equal(audio,restored)
            row=dict(member=e.filename,archive_crc32=f'{e.CRC:08x}',original_sha256=hashlib.sha256(data).hexdigest(),
                     file=target.name,sha256=hashlib.sha256(staged.read_bytes()).hexdigest(),frames=len(audio))
            if saved:
                assert row==saved[e.filename]
            staged.replace(target)
            rows.append(row)
    return rows
records=[]
with ThreadPoolExecutor(5) as pool:
    for rows in pool.map(fetch,[[entries[0]]] if args.pilot else groups):
        records.extend(rows)
        print(len(records),flush=True)
if not args.pilot:
    assert len(records)==3000
    if saved:
        assert records==previous['files']
    else:
        pending=manifest.with_suffix('.pending')
        pending.write_text(json.dumps(dict(url=url,files=records),indent=2)+'\n')
        pending.replace(manifest)
