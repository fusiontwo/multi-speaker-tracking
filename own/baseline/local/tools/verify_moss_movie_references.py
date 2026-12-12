"""Verify the time-tagged and untimed Movies releases against all 800 decoded input files."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import urllib.request

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
name='zhaochenyang20/movies800'
revision='b4bed059faee90114569a26197bea5e4a6a78c80'
with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{name}/revision/{revision}?blobs=true',timeout=30) as remote:
    tree=json.load(remote)
assert tree['sha']==revision
timed_source=json.loads((base/'locks/moss-movies.json').read_text())
timed={r['rfilename']:r for r in timed_source['files']}
original={r['rfilename']:r for r in tree['siblings']}
audio=[p for p in timed if p.startswith('validation/audio/')]
assert len(audio)==800 and set(audio)=={p for p in original if p.startswith('validation/audio/')}
source=root/'data/moss-movies'
for p in audio:
    with (source/p).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    assert timed[p]['lfs']['sha256']==original[p]['lfs']['sha256']==actual
metadata='validation/metadata.jsonl'
folder=root/'data/moss-movies-original'
(folder/'validation').mkdir(exist_ok=True,parents=True)
link=folder/'validation/audio'
if not link.exists():link.symlink_to(source/'validation/audio',target_is_directory=True)
else:assert link.resolve()==(source/'validation/audio').resolve()
with urllib.request.urlopen(f'https://huggingface.co/datasets/{name}/resolve/{revision}/{metadata}',timeout=30) as remote:
    data=remote.read()
assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==original[metadata]['blobId']
(folder/metadata).write_bytes(data)
(base/'locks/moss-movies-original.json').write_text(json.dumps(dict(id=name,sha=revision,files=[original[k] for k in sorted([*audio,metadata])]),indent=2)+'\n')
def rows(p):
    return {r['file_name']:r['transcription'] for line in p.read_text().splitlines() if (r:=json.loads(line))}
a=rows(folder/metadata)
b=rows(source/metadata)
assert a.keys()==b.keys() and len(a)==len(audio)
dur={r['file']:r['physical'] for r in json.loads((base/'evidence/inputs/moss-duration-basis.json').read_text())['movies']['rows']}
sys.path.insert(0,str(root/'src/sglang-eval'))
from benchmarks.metrics.transcribe_diarize_metrics import clean_no_speaker,split_clean_by_speaker
def clean(t):
    for p in (r'\s*\(.*?\)',r'<.*?>',r'\[(?!S\d+\]).*?\]'):t=re.sub(p,'',t)
    return t
checks=[]
for key in sorted(a):
    x,y=map(clean,[a[key],b[key]])
    sx,sy=[Counter(split_clean_by_speaker(v,implicit_single_speaker=True).values()) for v in (x,y)]
    checks.append(dict(id=key,original_nonempty=bool(a[key].strip()),timed_nonempty=bool(b[key].strip()),
        text_identical=clean_no_speaker(x)==clean_no_speaker(y),speaker_permuted_strings_identical=sx==sy,
        original_lexical_speakers=len(list(sx.elements())),timed_lexical_speakers=len(list(sy.elements()))))
def extent(ids):
    values=[dur[k] for k in ids]
    return dict(count=len(values),min_s=min(values),mean_s=statistics.mean(values),max_s=max(values))
result=dict(original_revision=revision,timed_revision=timed_source['sha'],audio_hashes_identical=len(audio),
    original_metadata_sha256=hashlib.sha256(data).hexdigest(),timed_metadata_sha256=hashlib.sha256((source/metadata).read_bytes()).hexdigest(),
    identical_text=sum(r['text_identical'] for r in checks),identical_speaker_content=sum(r['speaker_permuted_strings_identical'] for r in checks),
    original_nonempty=extent(r['id'] for r in checks if r['original_nonempty']),timed_nonempty=extent(r['id'] for r in checks if r['timed_nonempty']),
    original_lexical=extent(r['id'] for r in checks if r['original_lexical_speakers']),items=checks)
(base/'evidence/inputs/moss-movies-references.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='items'})
