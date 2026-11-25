"""Recover original full-length recordings from a pinned AMI diarization mirror."""
import concurrent.futures, hashlib, json, subprocess, sys, wave
from pathlib import Path
import pyarrow.parquet as pq
import requests
root=Path(sys.argv[1]).resolve()
repo='diarizers-community/ami'
rev='8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0'
files=requests.get(f'https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true',timeout=30)
files.raise_for_status()
sessions=(root/'upstream/ami-setup/lists/test.meetings.txt').read_text().split()
def extract(f):
    name=f['rfilename']
    directory=root/'assets/ami-mirror'
    path=directory/name
    path.parent.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}'
    if not path.exists():
        tmp=path.with_suffix('.partial')
        subprocess.run(['curl','-fsSL','--retry','3',url,'-o',str(tmp)],check=True)
        tmp.replace(path)
    with path.open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==f['lfs']['sha256']
    rows=[]
    mic={'sdm':'Array1-01','ihm':'Mix-Headset'}[name.split('/')[0]]
    for batch in pq.ParquetFile(path).iter_batches(columns=['audio'],batch_size=1):
        audio=batch.to_pylist()[0]['audio']
        fname=Path(audio['path']).name
        sess=next(s for s in sessions if s in fname)
        dest=directory/'wav'/mic/(sess+'.'+mic+'.wav')
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open('xb') as stream: stream.write(audio['bytes'])
        with wave.open(str(dest)) as w: assert w.getframerate()==16000 and w.getnchannels()==1
        rows.append(dict(session=sess,mic=mic,file=str(dest.relative_to(root)),source=url,source_sha256=f['lfs']['sha256'],sha256=hashlib.sha256(audio['bytes']).hexdigest()))
    print(name,len(rows),flush=True)
    return rows
selected=[f for f in files.json()['siblings'] if '/test-' in f['rfilename']]
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    rows=sum(list(pool.map(extract,selected)),[])
for m in ['Array1-01','Mix-Headset']:
    assert sorted(sessions)==sorted(r['session'] for r in rows if r['mic']==m)
(root/'evidence/ami-mirror.json').write_text(json.dumps(rows,indent=2)+'\n')
