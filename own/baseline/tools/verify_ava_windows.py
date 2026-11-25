"""Compare AVA's stated five-minute video windows with the published file-level protocol."""
import hashlib
import json
from pathlib import Path
from pyannote.metrics.diarization import DiarizationErrorRate, GreedyDiarizationErrorRate
from pyannote.database.util import load_rttm
from pyannote.core import Segment, Timeline

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
corpus=root/'data/ava-avd'
reported={ln.split()[0]:list(map(float,ln.split()[1:])) for ln in (root/'docs/pyannote-v3-AVA.eval').read_text().splitlines() if '_c_0' in ln}
prev=load_rttm(root/'docs/pyannote-v3-AVA.rttm')
assert set(prev)==set(reported) and len(prev)==54
truth_folder=corpus/'fixed-window'
truth_folder.mkdir(exist_ok=True)
diagnostics=[]
for uid,values in sorted(reported.items()):
    start=900+300*(int(uid[-2:])-1)
    source=(corpus/(uid+'.original.rttm')).read_text().splitlines()
    output=truth_folder/(uid+'.rttm')
    lines=[]
    for row in source:
        fields=row.split()
        fields[3]=f'{float(fields[3])-start:.6f}'
        lines.append(' '.join(fields))
    output.write_text('\n'.join(lines)+'\n')
    truth=load_rttm(output)[uid]
    observed=GreedyDiarizationErrorRate(collar=0,skip_overlap=False)(truth,prev[uid],uem=Timeline([Segment(0,300)],uri=uid),detailed=True)
    scores=[100*observed['diarization error rate'],observed['total'],observed['correct'],observed['false alarm'],observed['missed detection'],observed['confusion']]
    diagnostics.append(dict(uid=uid,start=start,reference_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                            scorer='GreedyDiarizationErrorRate',difference={k:score-values[i] for score,i,k in zip(scores,(0,1,2,4,6,8),('DER_pp','total','correct','FA','miss','confusion'))}))
print({k:max(abs(x['difference'][k]) for x in diagnostics) for k in diagnostics[0]['difference']})
(base/'evidence/inputs/ava-windows.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
