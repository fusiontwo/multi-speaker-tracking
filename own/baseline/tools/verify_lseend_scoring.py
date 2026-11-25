"""Measure how frame quantization and the AMI UEM affect a fixed fresh LS-EEND hypothesis."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from pyannote.core import Annotation,Segment
from pyannote.database.util import load_rttm,load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
report={}
for name,split in [('ls-ami-main','test'),('ls-ami-dev','dev')]:
    work=root/'outputs'/name
    source=root/'src/ami/only_words/rttms'/split
    default=DiarizationErrorRate(collar=0,skip_overlap=False)
    protocol=DiarizationErrorRate(collar=0,skip_overlap=False)
    separate_tracks=DiarizationErrorRate(collar=0,skip_overlap=False)
    separate_tracks_uem=DiarizationErrorRate(collar=0,skip_overlap=False)
    items=[]
    for f in sorted(work.glob('*.h5')):
        uid=f.stem
        with h5py.File(f) as h:activity=np.asarray(h['T_hat'])>.5
        hyp=Annotation(uri=uid)
        tracked=Annotation(uri=uid)
        for speaker,frames in enumerate(activity.T):
            edges=np.flatnonzero(np.diff(np.pad(frames.astype(int),(1,1))))
            for start,end in zip(edges[::2],edges[1::2]):
                segment=Segment(start*.1,end*.1)
                hyp[segment]=str(speaker)
                tracked[segment,str(speaker)]=str(speaker)
        ref=load_rttm(source/(uid+'.rttm'))[uid]
        uem=load_uem(root/'src/pyami/uems'/split/(uid+'.uem'))[uid]
        a,b=default(ref,hyp),protocol(ref,hyp,uem=uem)
        c,d=separate_tracks(ref,tracked),separate_tracks_uem(ref,tracked,uem=uem)
        items.append(dict(uid=uid,posterior_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                          no_UEM=100*a,published_AMI_UEM=100*b,distinct_tracks_no_UEM=100*c,
                          distinct_tracks_published_AMI_UEM=100*d))
    assert len(items)==(16 if split=='test' else 18)
    original=json.loads((work/'score.json').read_text())['DER_percent']
    report[split]=dict(raw_recordings=len(items),official_LS_EEND_frame_scorer=original,
        continuous_reference_default_UEM=100*abs(default),continuous_reference_AMI_UEM=100*abs(protocol),
        distinct_tracks_default_UEM=100*abs(separate_tracks),distinct_tracks_AMI_UEM=100*abs(separate_tracks_uem),items=items)
    print(split,original,100*abs(default),100*abs(protocol),flush=True)
(base/'evidence/inputs/lseend-scorer-diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
