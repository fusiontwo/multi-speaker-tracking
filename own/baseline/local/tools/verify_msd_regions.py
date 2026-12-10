"""Measure which public pyannote-database evaluation region reproduces MSDWild's published time accounting."""
import hashlib
import json
from pathlib import Path
import warnings
from pyannote.core import Segment, Timeline
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import GreedyDiarizationErrorRate
from pyannote.database.util import get_annotated
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
rows=json.loads((root/'data/diarization-benchmarks/msdwild/manifest.json').read_text())
legacy=load_rttm(root/'docs/pyannote-v3-MSDWILD.rttm')
table={r[0]:list(map(float,r[1:])) for ln in (root/'docs/pyannote-v3-MSDWILD.eval').read_text().splitlines() if (r:=ln.split()) and r[0] in legacy}
metrics={(run,region):GreedyDiarizationErrorRate(collar=0,skip_overlap=False) for run in ('legacy','community') for region in ('audio','annotation')}
stats=[]
for row in rows:
    uid=row['uid']
    ref=load_rttm(row['ref'])[uid]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        region=get_annotated({'annotation':ref})
    assert region.extent()==ref.get_timeline().extent()
    regions={'audio':Timeline([Segment(0,sf.info(row['file']).duration)],uri=uid),'annotation':region}
    data={}
    for name,hyp in [('legacy',legacy[uid]),('community',load_rttm(root/'outputs/community-msdwild'/(uid+'.rttm'))[uid])]:
        for key,uem in regions.items():
            s=metrics[name,key](ref,hyp,uem=uem,detailed=True)
            data[name+'_'+key]={k:float(s[k]) for k in ('diarization error rate','total','correct','false alarm','missed detection','confusion')}
    stats.append(dict(uid=uid,published_total=table[uid][1],published_FA=table[uid][4],published_miss=table[uid][6],published_confusion=table[uid][8],interval=[region.extent().start,region.extent().end],scores=data))
assert len(stats)==len(table)==490
error={}
for region in ('audio','annotation'):
    key='legacy_'+region
    error[region]={}
    for label,column in [('total','published_total'),('false alarm','published_FA'),('missed detection','published_miss'),('confusion','published_confusion')]:
        diff=[abs(s['scores'][key][label]-s[column]) for s in stats]
        error[region][label]=dict(max_seconds=max(diff),within_0_02s=sum(v<=.02 for v in diff))
report=dict(recordings=len(stats),legacy_source_sha256=hashlib.sha256((root/'docs/pyannote-v3-MSDWILD.rttm').read_bytes()).hexdigest(),
    official_reference_commit='b9f97946f7001e86f643d893811fbded918407bc',regions=error,
    diagnostics_DER_percent={run+'_'+region:100*float(abs(m)) for (run,region),m in metrics.items()},rows=stats)
(base/'evidence/inputs/community-msdwild-regions.json').write_text(json.dumps(report,indent=2)+'\n')
print(error,report['diagnostics_DER_percent'],flush=True)
