"""Recover RAMC test audio and reproduce the publisher's two-decimal RTTM conversion."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
region=root/'data/ramc'
archive=region/'test.tar.gz'
split=json.loads((base/'locks/ramc-split.json').read_text())
expected={Path(v).stem for v in split['ids']}
release=json.loads((base/'locks/ramc-audio.json').read_text())['files'][0]
def sha(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
assert sha(archive)==release['lfs']['sha256']
audio=region/'audio'
audio.mkdir(exist_ok=True)
out=root/'data/diarization-benchmarks/ramc'
out.mkdir(exist_ok=True,parents=True)
metadata={}
with tarfile.open(archive,'r|gz') as t:
    for member in t:
        p=Path(member.name)
        if not member.isfile() or p.stem not in expected:continue
        raw=t.extractfile(member).read()
        entry=metadata.setdefault(p.stem,dict(uid=p.stem))
        digest=hashlib.sha256(raw).hexdigest()
        if p.suffix=='.wav':
            pcm,sr=sf.read(io.BytesIO(raw),dtype='int16')
            assert sr==16000 and pcm.ndim==1 and sf.info(io.BytesIO(raw)).subtype=='PCM_16'
            dst=audio/(p.stem+'.flac')
            if not dst.exists():sf.write(dst,pcm,sr,subtype='PCM_16')
            restored,_=sf.read(dst,dtype='int16')
            assert np.array_equal(pcm,restored)
            entry.update(file=str(dst),sha256=sha(dst),frames=len(pcm),original_wav_sha256=digest)
        elif p.suffix=='.txt':
            sp=[]
            for line in raw.decode('utf-8-sig').splitlines():
                fields=line.split('\t',4)
                start,end=fields[0][1:-1].split(',')
                duration=str(round(float(end)-float(start),2))
                sp.append(f'SPEAKER {p.stem} 1 {start} {duration} <NA> <NA> {fields[1]} <NA> <NA>')
            dst=out/(p.stem+'.rttm')
            dst.write_text('\n'.join(sp)+'\n')
            entry.update(ref=str(dst),reference_sha256=sha(dst),original_txt_sha256=digest)
assert set(metadata)==expected and all('ref' in r and 'file' in r for r in metadata.values())
rows=[metadata[k] for k in sorted(metadata)]
(out/'rttm').write_text(''.join(Path(row['ref']).read_text() for row in rows))
(out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
print(len(rows),sum(r['frames'] for r in rows)/16000/3600,'hours')
