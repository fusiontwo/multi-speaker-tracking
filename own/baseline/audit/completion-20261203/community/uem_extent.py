"""Reconstruct publicly observed calibration masks without looking at diarization scores."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from pyannote.core import Segment, Timeline, Annotation
from pyannote.database.util import load_rttm,load_uem

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'.artifacts/outputs'
LOCAL=BASE/'community-benchmark-msdwild'
PUBLIC=BASE/'community-published-msdwild-20261203/frames'
DEST=BASE/'community-published-msdwild-20261203/uem-extents'
RULES=('audio','annotation_extent','zero_to_last','turn_union')


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(p.read_bytes())

def store(p,v):
    q=p.with_suffix('.pending')
    q.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
    q.replace(p)

def scopes(uri, ref, audio):
    turn=ref.get_timeline().support()
    span=turn.extent()
    return dict(audio=audio,annotation_extent=Timeline([span],uri=uri),
                zero_to_last=Timeline([Segment(0,span.end)],uri=uri),turn_union=turn)

def main():
    source=HERE/'msdwild-2024.json'
    prior=read(source)
    rosters=read(PUBLIC/'index.json')
    truth=LOCAL/'protocol/truth'
    audio=load_uem(str(LOCAL/'protocol/test.uem'))
    assert sorted(audio)==sorted(rosters)==sorted(prior['recordings']) and len(rosters)==490
    binding=dict(code=sha(Path(__file__)),reference_check=sha(source),design=sha(HERE/'uem-registration.md'))
    DEST.mkdir(exist_ok=True)
    records={}
    for uid in sorted(rosters):
        p=DEST/(uid+'.json')
        origin=dict(binding=binding,reference=sha(truth/(uid+'.rttm')),frame_file=sha(PUBLIC/(uid+'.npz')))
        if p.exists():
            row=read(p)
            assert origin==row['origin']
        else:
            ref=load_rttm(str(truth/(uid+'.rttm')))[uid]
            scope=scopes(uid,ref,audio[uid])
            anns={name:v.support().to_annotation().rename_labels(generator=itertools.cycle(['uem'])) for name,v in scope.items()}
            diffs={k:0 for k in RULES}
            with np.load(PUBLIC/(uid+'.npz')) as f:
                x=f['uem'].reshape(-1,293).astype(bool)
            changes=np.diff(x.astype(np.int8),axis=1)
            for i,target in enumerate(x):
                segment=Segment(i*1.25,i*1.25+5.)
                for name,ann in anns.items():
                    predicted=ann.discretize(support=segment,resolution=5./293,duration=5.,labels=['uem']).data[:,0]>.5
                    diffs[name]+=int((predicted!=target).sum())
            assert diffs['audio']==prior['recordings'][uid]['uem_differences']
            row=dict(origin=origin,differences=diffs,frames=int(x.size),published_chunks_with_multiple_changes=int((np.count_nonzero(changes,axis=1)>1).sum()))
            store(p,row)
        records[uid]=row
    total={k:sum(r['differences'][k] for r in records.values()) for k in RULES}
    exact={k:sum(r['differences'][k]==0 for r in records.values()) for k in RULES}
    assert exact['audio']==176
    scores={}
    if any(total[k]==0 for k in RULES):
        from pyannote.metrics.diarization import DiarizationErrorRate
        for arm,folder in [('A',LOCAL),('B',BASE/'community-benchmark-independent-msdwild')]:
            for rule in ('audio',*[k for k in RULES if k!='audio' and not total[k]]):
                metric=DiarizationErrorRate(collar=0,skip_overlap=False)
                for uid in sorted(records):
                    ref=load_rttm(str(truth/(uid+'.rttm')))[uid]
                    hyp=Annotation(uri=uid)
                    for start,end,track,label in read(folder/'native-details'/(uid+'.json'))['segments']:
                        hyp[Segment(start,end),track]=label
                    metric(ref,hyp,uem=scopes(uid,ref,audio[uid])[rule])
                scores[arm+'-'+rule]=100*abs(metric)
            assert abs(scores[arm+'-audio']-read(folder/'score.json')['DER_percent'])<1e-6
    store(HERE/'uem-extents.json',dict(binding=binding,exact_recordings=exact,differing_frames=total,
          chunks_with_multiple_changes=sum(r['published_chunks_with_multiple_changes'] for r in records.values()),
          diagnostic_der=scores,reference_2025=False,recordings=len(records),rows=str(DEST)))
    print(exact,total,scores)

if __name__=='__main__':main()
