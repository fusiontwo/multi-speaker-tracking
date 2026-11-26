"""Compare every summary's released STNO frontend to the original NOTSOFAR speaker intervals."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from lhotse import CutSet
from transformers import AutoProcessor

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
source=root/'src/dixtral/src'
sys.path.insert(0,str(source))
from data.local_datasets import TS_QA_Dataset

parser=argparse.ArgumentParser()
parser.add_argument('--pilot',action='store_true')
args=parser.parse_args()
cutset=root/'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset_qa.jsonl.gz'
published=json.loads((base/'evidence/inputs/nsf-microsoft-origin.json').read_text())
hashes={r['path']:r['sha256'] for r in published['files']}
cut_hash=hashlib.sha256(cutset.read_bytes()).hexdigest()
assert cut_hash==json.loads((base/'evidence/inputs/dixtral-eval-roster.json').read_text())['cutset_sha256']
cuts=CutSet.from_file(cutset).to_eager()
extractor=AutoProcessor.from_pretrained(root/'models/dixtral',trust_remote_code=True).feature_extractor
dataset=TS_QA_Dataset([cuts],feature_extractor=extractor)
step=dataset.model_features_subsample_factor*extractor.hop_length
assert step==320 and extractor.n_samples==480000
rows=[]
turns=0
for cut in cuts:
    rate=cut.sampling_rate
    assert rate==16000 and cut.start==0
    original=Path(cut.recording.sources[0].source).parent.parent/'gt_transcription.json'
    raw=original.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==hashes[str(original.relative_to(root/'data/nsf-audio'))]
    intervals=[]
    for segment in json.loads(raw,parse_float=Decimal):
        start=round(Decimal(segment['start_time'])*rate)
        end=round(Decimal(segment['end_time'])*rate)
        intervals.append((segment['speaker_id'],start,end))
    assert Counter(intervals)==Counter((s.speaker,round(s.start*rate),round(s.end*rate)) for s in cut.supervisions)
    turns+=len(intervals)
    frame_count=((cut.num_samples+extractor.n_samples-1)//extractor.n_samples)*extractor.n_samples//step
    speakers={s[0] for s in intervals}
    active={speaker:np.zeros(frame_count,dtype=bool) for speaker in speakers}
    boundaries=np.zeros(frame_count,dtype=bool)
    for speaker,start,end in intervals:
        active[speaker][start//step:(end+step-1)//step]=True
        for idx in (start//step,(end+step-1)//step):
            boundaries[max(0,idx-1):idx+1]=True
    n_active=np.sum(list(active.values()),axis=0)
    for speaker,questions in cut.custom['speakers'].items():
        if not any(q['qa_type']=='summary' for q in questions):
            continue
        official=dataset.get_stno_mask(cut,speaker)
        assert official.shape==(frame_count,4) and np.all(official.sum(axis=1)==1)
        classes=np.argmax(official,axis=1).astype(np.uint8)
        expected=np.select([n_active==0,active[speaker]&(n_active==1),~active[speaker]],[0,1,2],default=3).astype(np.uint8)
        changes=classes!=expected
        rows.append(dict(cut=cut.id,speaker=speaker,frames=frame_count,
                         official_mask_sha256=hashlib.sha256(classes.tobytes()).hexdigest(),
                         integer_time_reference_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
                         different=int(np.count_nonzero(changes)),away_from_interval_edges=int(np.count_nonzero(changes&~boundaries))))
    if args.pilot:
        break
if not args.pilot:
    assert len(rows)==758 and len({r['cut'] for r in rows})==160
result=dict(publisher=published['repo'],microsoft_revision=published['revision'],cutset_sha256=cut_hash,
    matched_source_intervals=turns,prompts=len(rows),target_frames=sum(r['frames'] for r in rows),
    different_frames=sum(r['different'] for r in rows),away_from_interval_edges=sum(r['away_from_interval_edges'] for r in rows),
    official_dataloader_sha256=hashlib.sha256((source/'data/local_datasets.py').read_bytes()).hexdigest(),rows=rows)
dest=base/'evidence/inputs'/('dixtral-speaker-masks-pilot.json' if args.pilot else 'dixtral-speaker-masks.json')
dest.write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='rows'},flush=True)
