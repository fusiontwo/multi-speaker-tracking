"""Compare MSDWild and VoxConverse regions and labels to the previous release's per-file official reports."""
import hashlib
import json
from pathlib import Path

from pyannote.core import Segment, Timeline, Annotation
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import GreedyDiarizationErrorRate
import requests
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
repository='pyannote/hf-speaker-diarization-3.1'
revision='0c6d72ac70c2dca2b11b236f5ca3d54d0c133109'
api=requests.get(f'https://api.github.com/repos/{repository}/git/trees/{revision}',params={'recursive':1},timeout=30)
api.raise_for_status()
tree={r['path']:r['sha'] for r in api.json()['tree'] if r['type']=='blob'}
result={}
for dataset,key,n in [('MSDWILD','msdwild',490),('VoxConverse','voxconverse',232)]:
    corpus=root/('data/diarization-benchmarks/msdwild' if key=='msdwild' else 'data/voxconverse')
    roster=json.loads((corpus/'manifest.json').read_text())
    ids={r['uid']:r for r in roster}
    assert len(ids)==len(roster)==n
    outputs={}
    hashes={}
    for extension in ('eval','rttm'):
        path=f'reproducible_research/{dataset}.SpeakerDiarization.Benchmark.test.{extension}'
        p=root/'docs'/('pyannote-v3-'+dataset+'.'+extension)
        if not p.is_file():
            q=requests.get(f'https://raw.githubusercontent.com/{repository}/{revision}/{path}',timeout=45)
            q.raise_for_status()
            p.write_bytes(q.content)
        data=p.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()==tree[path]
        hashes[extension]=hashlib.sha256(data).hexdigest()
        outputs[extension]=p
    hypotheses=load_rttm(outputs['rttm'])
    published={a[0]:list(map(float,a[1:])) for ln in outputs['eval'].read_text().splitlines() if (a:=ln.split()) and a[0] in ids}
    assert len(published)==n and set(hypotheses)<=set(ids)
    checks=[]
    m=GreedyDiarizationErrorRate(collar=0,skip_overlap=False)
    for uid,row in ids.items():
        audio=Path(row['file']) if key=='msdwild' else corpus/'audio'/(uid+'.flac')
        path=Path(row['ref']) if key=='msdwild' else corpus/'refs'/(uid+'.rttm')
        ref=load_rttm(path)[uid]
        info=sf.info(audio)
        vals=m(ref,hypotheses.get(uid,Annotation(uri=uid)),uem=Timeline([Segment(0,info.frames/info.samplerate)],uri=uid),detailed=True)
        actual=[100*vals['diarization error rate'],vals['total'],vals['correct'],vals['false alarm'],vals['missed detection'],vals['confusion']]
        diffs={k:v-published[uid][col] for k,v,col in zip(('DER_pp','reference_seconds','correct_seconds','FA_seconds','miss_seconds','confusion_seconds'),actual,(0,1,2,4,6,8))}
        checks.append(dict(uid=uid,difference=diffs))
    maxdiff={k:max(abs(r['difference'][k]) for r in checks) for k in checks[0]['difference']}
    result[key]=dict(repository=repository,revision=revision,source_sha256=hashes,recordings=len(checks),maximum_abs_difference=maxdiff,
        observed_prior_DER_percent=100*abs(m),per_recording=checks)
    print(key,n,maxdiff,flush=True)
(base/'evidence/inputs/community-msd-vox-protocol.json').write_text(json.dumps(result,indent=2)+'\n')
