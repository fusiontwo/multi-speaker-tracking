"""Compare all near/far annotation times and construct the documented mix from recording start."""
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import textgrid

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
src=root/'data/alimeeting'
dest=root/'data/nemotron-eval'
manifest=json.loads((src/'manifest.json').read_text())
labels=json.loads((src/'annotations.json').read_text())
assert manifest['archive_sha256']==labels['archive_sha256']
near=defaultdict(list)
for row in manifest['files']:
    if row['channels']==1:
        p=src/row['file']
        near['_'.join(p.stem.split('_')[:2])].append(p)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def turns(tier):
    return [(iv.minTime,iv.maxTime,iv.mark.strip()) for iv in tier if iv.mark.strip()]
def read_grid(p):
    lock=next(r for r in labels['files'] if src/r['file']==p)
    assert sha(p)==lock['sha256']
    return textgrid.TextGrid.fromFile(str(p))
rows=[]
for uid,channels in sorted(near.items()):
    far=read_grid(src/'TextGrid/far'/(uid+'.TextGrid'))
    stats=[]
    counts=[]
    for audio in sorted(channels):
        grid=read_grid(src/'TextGrid/near'/(audio.stem+'.TextGrid'))
        assert len(grid)==1
        speaker=audio.stem.split('_N_')[-1]
        f=turns(next(t for t in far if t.name.endswith(speaker)))
        n=turns(grid[0])
        size=sf.info(audio).frames
        stats.append(dict(source=audio.name,frames=size,near_intervals=len(n),far_intervals=len(f),
                          identical_turn_times_and_text=n==f,last_annotated_sample=round(max(t[1] for t in n)*16000)))
        counts.append(size)
    path=dest/(uid+'.flac')
    if len(set(counts))!=1 and not path.exists():
        with ExitStack() as stack:
            ff=[stack.enter_context(sf.SoundFile(p)) for p in sorted(channels)]
            with sf.SoundFile(path,mode='w',channels=1,samplerate=16000,subtype='PCM_24') as out:
                for start in range(0,max(counts),65536):
                    n=min(65536,max(counts)-start)
                    out.write(np.mean([f.read(n,dtype='float32',fill_value=0) for f in ff],axis=0))
    assert sf.info(path).frames==max(counts)
    ref=root/'src/forced/AliMeeting/Test_Ali_far'/(uid+'.rttm')
    rows.append(dict(condition='ali-near',session=uid,frames=max(counts),file=str(path),ref=str(ref),sha256=sha(path),reference_sha256=sha(ref),
                     headsets=stats,tail_zero_pad_samples=max(counts)-min(counts)))
assert len(rows)==20
(dest/'ali-mhm.json').write_text(json.dumps(rows,indent=2)+'\n')
print(len(rows),sum(len(r['headsets']) for r in rows),sum(s['identical_turn_times_and_text'] for r in rows for s in r['headsets']),
      max(r['tail_zero_pad_samples'] for r in rows),sum(max(s['last_annotated_sample'] for s in r['headsets'])>min(s['frames'] for s in r['headsets']) for r in rows))
