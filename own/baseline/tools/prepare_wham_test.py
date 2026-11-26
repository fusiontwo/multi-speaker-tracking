"""Verify the full WHAM! test split against S3's ZIP directory, storing lossless decoded audio."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import zlib

import numpy as np
import requests
import soundfile as sf
from zipfile import ZipInfo

from verify_audio_archive import fetch_range

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
out=root/'data/wham-test'
url='https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip'
out.mkdir(exist_ok=True)
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--pilot',action='store_true')
p.add_argument('--regional-tail',type=int,metavar='MEMBERS',help='Restore a suffix of the locked original ZIP through the official regional S3 endpoint.')
args=p.parse_args()
if args.regional_tail is not None and not 1<=args.regional_tail<=3000:
    p.error('--regional-tail must be between 1 and 3000')
guard=(out/('.restore-regional-tail.lock' if args.regional_tail else '.restore.lock')).open('a')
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
archive_lock=Path(__file__).resolve().parents[1]/'locks/wham-test-zip.json.gz'
directory=json.loads(gzip.decompress(archive_lock.read_bytes()))
assert directory['url']==url
download_url=url
if args.regional_tail:
    assert len(saved)==3000, 'A suffix restore requires the original complete SHA-256 manifest.'
    download_url='https://s3.us-east-1.amazonaws.com/my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7/wham_noise.zip'
with requests.get(download_url,headers={'Range':'bytes=-8192','Accept-Encoding':'identity'},timeout=(15,45)) as end_of_zip:
    size=directory['zip_bytes']
    assert end_of_zip.status_code==206 and end_of_zip.headers['Content-Range']==f'bytes {size-8192}-{size-1}/{size}'
    assert end_of_zip.headers['ETag']==directory['etag']
    trailer=end_of_zip.content
    assert len(trailer)==8192 and trailer[-22:-18]==b'PK\x05\x06' and trailer[-2:]==b'\0\0'
entries=[]
original_sha={}
for entry in directory['entries']:
    name=entry['name']
    assert name.startswith('wham_noise/tt/') and name.endswith('.wav') and name not in original_sha
    item=ZipInfo(name)
    item.header_offset=entry['offset']
    item.file_size=entry['size']
    item.compress_size=entry['compressed']
    item.compress_type=entry['method']
    item.CRC=entry['crc32']
    entries.append(item)
    original_sha[name]=entry['original_sha256']
assert len(entries)==len(original_sha)==3000 and entries==sorted(entries,key=lambda item:item.header_offset)
if args.regional_tail:
    entries=entries[-args.regional_tail:]
    if args.pilot:
        missing=[e for e in reversed(entries) if not (out/saved[e.filename]['file']).is_file()]
        entries=missing[:1] or entries[-1:]
groups=[]
for entry in entries:
    if not groups or entry.header_offset-groups[-1][0].header_offset>2_000_000:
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
    blob=fetch_range(download_url,directory['zip_bytes'],first,end)
    assert len(blob)==end-first+1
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
        assert hashlib.sha256(data).hexdigest()==original_sha[e.filename]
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
if args.regional_tail:
    assert records==[saved[e.filename] for e in (entries[:1] if args.pilot else entries)]
    proof=dict(endpoint=download_url,original_url=url,etag=directory['etag'],verified=len(records),
               canonical_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),records=records)
    dest=Path(__file__).resolve().parents[1]/'evidence/inputs'/('wham-regional-tail-'+('pilot' if args.pilot else str(args.regional_tail))+'.json')
    pending=dest.with_suffix('.pending')
    pending.write_text(json.dumps(proof,indent=2)+'\n')
    pending.replace(dest)
elif not args.pilot:
    assert len(records)==3000
    if saved:
        assert records==previous['files']
    else:
        pending=manifest.with_suffix('.pending')
        pending.write_text(json.dumps(dict(url=url,files=records),indent=2)+'\n')
        pending.replace(manifest)
