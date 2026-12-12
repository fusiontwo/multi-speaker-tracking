"""Verify the official VoxConverse v0.3 RTTMs and the complete raw evaluation split."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq
import requests
import soundfile as sf
import numpy as np

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
out=root/'data/voxconverse'
release=json.loads((base/'locks/voxconverse-refs.json').read_text())
shards=json.loads((base/'locks/voxconverse-audio.json').read_text())
refdir=out/'refs'
parser=argparse.ArgumentParser()
parser.add_argument('--references-only',action='store_true',help='Recover original RTTMs for a saved source-audio manifest.')
args=parser.parse_args()
refdir.mkdir(exist_ok=True)
def get_ref(item):
    uid,blob=item
    dest=refdir/(uid+'.rttm')
    stored=root/'staging/voxconverse-refs'/release['commit']/(uid+'.rttm')
    clean_reference=root/'outputs/community-benchmark-voxconverse/protocol/truth'/(uid+'.rttm')
    blob_id=lambda raw: hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if dest.exists():data=dest.read_bytes()
    elif stored.exists():data=stored.read_bytes()
    elif clean_reference.is_file() and blob_id(clean_reference.read_bytes())==blob:data=clean_reference.read_bytes()
    else:
        url=f"https://raw.githubusercontent.com/{release['repo']}/{release['commit']}/test/{quote(uid)}.rttm"
        res=requests.get(url,timeout=(8,30));res.raise_for_status();data=res.content
    assert blob_id(data)==blob
    stored.parent.mkdir(parents=True,exist_ok=True)
    if not stored.exists():stored.write_bytes(data)
    if not dest.exists():dest.write_bytes(data)
    return uid,hashlib.sha256(data).hexdigest()
with ThreadPoolExecutor(max_workers=8) as pool: refs=dict(pool.map(get_ref,release['rttm'].items()))
if args.references_only:
    original=json.loads((out/'manifest.json').read_text())
    assert refs=={r['uid']:r['reference_sha256'] for r in original} and len(refs)==232
    print(len(refs),'original reference files verified')
    raise SystemExit
roster=[]
audio_dir=out/'audio'
audio_dir.mkdir(exist_ok=True)
for shard in shards['files']:
    p=out/shard['rfilename']
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==shard['lfs']['sha256']
    for index,b in enumerate(pq.ParquetFile(p).iter_batches(columns=['audio'],batch_size=1)):
        audio=b['audio'][0].as_py()
        uid=Path(audio['path']).stem
        data=audio['bytes']
        info=sf.info(io.BytesIO(data))
        assert info.channels==1 and info.samplerate==16000
        assert info.subtype=='PCM_16'
        pcm,_=sf.read(io.BytesIO(data),dtype='int16')
        dest=audio_dir/(uid+'.flac')
        if not dest.exists():sf.write(dest,pcm,info.samplerate,subtype='PCM_16')
        restored,sr=sf.read(dest,dtype='int16')
        assert sr==info.samplerate and np.array_equal(restored,pcm)
        roster.append(dict(uid=uid,shard=shard['rfilename'],index=index,sha256=hashlib.sha256(data).hexdigest(),
                           lossless_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),reference_sha256=refs[uid],frames=info.frames))
assert len(roster)==len(refs)==232 and {r['uid'] for r in roster}==set(refs)
(out/'manifest.json').write_text(json.dumps(roster,indent=2)+'\n')
print(len(roster),sum(r['frames'] for r in roster)/16000/3600,'hours')
