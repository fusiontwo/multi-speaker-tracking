"""Locate the effect of the verified CHiME annotation transform on new full-split predictions."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
reference=json.loads((base/'evidence/inputs/diarizen-nsf-reference.json').read_text())
assert reference['training_speaker_partition_exact']==reference['training_normalized_exact']==526
new=root/'data/diarizen-nsf-reference'
old=root/'data/diarization-benchmarks/nsf'
raw=root/'outputs/diarizen-nsf'
rows=json.loads((raw/'recordings.json').read_text())
assert len(rows)==len({r['uri'] for r in rows})==160
assert hashlib.sha256((new/'rttm').read_bytes()).hexdigest()==reference['test_rttm_sha256']
for r in rows:
    assert hashlib.sha256((raw/(r['uri']+'.rttm')).read_bytes()).hexdigest()==r['output_sha256']
py=root/'env/diarizen-gpu/bin/python'
scorer=root/'src/diarizen/dscore/score.py'
result={}
for first in (True,False):
    ids=[r['uri'] for r in rows[:1 if first else len(rows)]]
    for name,folder in [('original',old),('chime',new)]:
        ref=folder/(ids[0]+'.rttm' if first else 'rttm')
        output=raw/('dscore-nsf-'+name+('-pilot' if first else '')+'.txt')
        if not output.exists():
            with output.with_suffix('.partial').open('w') as f:
                subprocess.run([str(py),str(scorer),'-r',str(ref),'-s',*[str(raw/(uid+'.rttm')) for uid in sorted(ids)],
                    '--collar','0','--n_digits','15'],stdout=f,check=True)
            output.with_suffix('.partial').replace(output)
        match=re.search(r'^\*+ OVERALL \*+\s+([\d.]+)',output.read_text(),re.M)
        result[output.name]=dict(recordings=len(ids),DER_percent=float(match[1]),reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest())
(base/'evidence/inputs/diarizen-nsf-score.json').write_text(json.dumps(result,indent=2)+'\n')
print(result,flush=True)
