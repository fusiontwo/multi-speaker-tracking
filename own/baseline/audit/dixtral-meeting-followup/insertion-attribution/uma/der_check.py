"""Independent continuous-time pyannote DER on the common UEM."""
from importlib.metadata import version
from pathlib import Path
import json
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
here=Path(__file__).resolve().parent
base=here.parents[3]
load=lambda p:json.loads(p.read_bytes())
p=load(base/'audit/uma16-inference-20261203/metrics.json')
program=load(Path(p['episode']).parents[2]/'programs/Bmr031/program.json')
uem=Timeline(segments=[Segment(0,16)])
def make(rows):
    obj=Annotation(uri='uma16-16s')
    for i,(a,b,spk) in enumerate(rows):
        if b>a:obj[Segment(a,b),i]=spk
    return obj
result={}
for name in ('community','diarizen','diarizen-v2','lseend','nemotron'):
    hyp=[]
    for l in (Path(p['artifact_directory'])/(name+'.rttm')).read_text().splitlines():
        f=l.split()
        hyp.append((float(f[3]),float(f[3])+float(f[4]),f[7]))
    result[name]={}
    for k,lex in [('all_events',False),('lexical_turns',True)]:
        ref=make([(max(0,a),min(16,b),s['id']) for s in program['participants']
                   for a,b,l in s['segments_s'] if not lex or l])
        der=DiarizationErrorRate(collar=0,skip_overlap=False)
        result[name][k]=der(ref,make(hyp),uem=uem,detailed=True)
(here/'independent-der.json').write_text(json.dumps(dict(version=version('pyannote.metrics'),results=result),indent=2)+'\n')
