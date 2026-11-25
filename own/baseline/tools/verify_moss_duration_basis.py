"""Compare physical and annotated extents and nonempty populations to Table 1."""
import hashlib
import json
from pathlib import Path
import re
import statistics

import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
timestamp=re.compile(r'\[([\d.]+)\]')
report={}
for key in ('movies','google','aishell'):
    folder=root/'data'/('moss-'+key)/'validation'
    manifest=folder/'metadata.jsonl'
    data=[json.loads(ln) for ln in manifest.read_text().splitlines()]
    rows=[]
    for row in data:
        audio=folder/row['file_name']
        info=sf.info(audio)
        text=row['transcription']
        stamps=list(timestamp.finditer(text))
        assert len(stamps)%2==0
        turns=[(float(a[1]),float(b[1]),text[a.end():b.start()]) for a,b in zip(stamps[::2],stamps[1::2])]
        assert all(a<=b for a,b,_ in turns)
        speakers=set(re.findall(r'\[(S\d+)\]',text))
        rows.append(dict(file=row['file_name'],physical=info.frames/info.samplerate,
            metadata_nonempty=bool(text.strip()),speaker_count=len(speakers),segments=len(turns),
            nonspeaker_events=sum(re.match(r'\s*\[S\d+\]',t) is None for _,_,t in turns),
            start=min(x[0] for x in turns) if turns else None,end=max(x[1] for x in turns) if turns else None,
            span=max(x[1] for x in turns)-min(x[0] for x in turns) if turns else None))
    def summary(values):
        return dict(n=len(values),min=min(values),mean=statistics.mean(values),max=max(values))
    report[key]=dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),all_physical=summary([v['physical'] for v in rows]),
        nonempty_physical=summary([v['physical'] for v in rows if v['metadata_nonempty']]),
        end=summary([v['end'] for v in rows if v['end'] is not None]),span=summary([v['span'] for v in rows if v['span'] is not None]),
        nonempty_speakers=summary([v['speaker_count'] for v in rows if v['metadata_nonempty']]),rows=rows)
    print(key,{k:v for k,v in report[key].items() if k not in ('rows','manifest_sha256')},flush=True)
(base/'evidence/inputs/moss-duration-basis.json').write_text(json.dumps(report,indent=2)+'\n')
