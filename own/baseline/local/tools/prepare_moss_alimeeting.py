"""Pair original far-mic meeting transcripts with verified mean-channel audio, in time order."""
import hashlib
import json
from pathlib import Path

import textgrid
import soundfile as sf

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
data=root/'data/alimeeting'
archive=json.loads((data/'manifest.json').read_text())
labels=json.loads((data/'annotations.json').read_text())
assert labels['archive_sha256']==archive['archive_sha256']
refs={Path(i['file']).stem:i for i in labels['files'] if '/far/' in i['file']}
rows=[]
for item in sorted((m for m in archive['files'] if m['channels']==8),key=lambda m:m['file']):
    name=Path(item['file']).stem
    key=name.rsplit('_',1)[0]
    entry=refs[key]
    file=data/entry['file']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==entry['sha256']
    audio=data/'far_mean'/(name+'.flac')
    info=sf.info(audio)
    assert info.channels==1 and info.samplerate==16000 and info.frames==item['frames']
    grid=textgrid.TextGrid()
    grid.read(str(file),round_digits=15)
    turns=sorted((iv.minTime,iv.maxTime,t.name,iv.mark.strip()) for t in grid.tiers for iv in t if iv.mark.strip())
    assert turns
    speakers={}
    text=[]
    for start,end,person,words in turns:
        speaker=speakers.setdefault(person,len(speakers)+1)
        text.append(f'[{start:.2f}][S{speaker:02d}]{words}[{end:.2f}]')
    with audio.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    rows.append(dict(file_name=name+'.flac',sha256=digest,textgrid_sha256=entry['sha256'],frames=info.frames,
                     speakers=speakers,transcription=''.join(text),segments=len(turns)))
assert len(rows)==len(refs)==20
dest=data/'moss-far-mean.jsonl'
dest.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
print(len(rows),'raw meetings and TextGrids',hashlib.sha256(dest.read_bytes()).hexdigest())
