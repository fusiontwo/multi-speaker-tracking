"""Replay the two frozen text encoders without mutating frozen proxy artifacts."""
import os,sys,json,csv,hashlib,collections
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'evaluation/linguistic_proxy'))
import measure
import numpy as np
import torch
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
dst=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
with (root/'manifests/blind_review.csv').open() as f:rows=list(csv.DictReader(f))
with (root/'evaluation/linguistic_proxy/membership.csv').open() as f:old=list(csv.DictReader(f))
en={};targets=[]
for r in rows:
    profile=collections.defaultdict(list)
    for s,t in json.loads(r['enrollment']):profile[s].append(t)
    en[r['meeting_id']]=profile;targets.append((tuple(json.loads(r['history'])),r['text']))
texts=list(dict.fromkeys([((),t) for prof in en.values() for examples in prof.values() for t in examples]+targets))
audit={}
for name in ['minilm','mpnet']:
    vec,drop=measure.vectors(name,texts,256,'cpu');mismatches=[];err=[]
    for r,current,ref in zip(rows,targets,old):
        scores={s:[float(vec[current]@vec[(),t]) for t in ex] for s,ex in en[r['meeting_id']].items()}
        candidates=','.join(measure.feasible(scores))
        if candidates!=ref[name+'_candidates']:mismatches.append([r['meeting_id'],r['utterance_id']])
        before=json.loads(ref[name+'_cosines']);err.extend(abs(x-y) for s in scores for x,y in zip(scores[s],before[s]))
    audit[name]=dict(n=len(rows),max_abs_cosine_difference=float(max(err)),candidate_mismatches=mismatches,device='cpu',checkpoint_sha256=measure.digest(measure.HERE/'checkpoint'/name/'model.safetensors'))
    (dst/'encoder_repeat.json').write_text(json.dumps(audit,indent=2))
    print(name,audit[name],flush=True)
