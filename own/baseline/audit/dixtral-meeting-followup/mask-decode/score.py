"""Seal all complete predictions before opening any scoring transcript."""
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import meeteval
import numpy as np
from meeteval.wer.wer.siso import siso_word_error_rate
from txt_norm import get_text_norm

out=Path(__file__).resolve().parent
names=['native','turn','word']
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(filename, data):
    (out/filename).write_text(json.dumps(data,indent=2)+'\n')
files=[out/f'{name}-hypotheses.json' for name in names]
arms={name:json.loads(path.read_bytes()) for name,path in zip(names,files)}
spks=[x['speaker'] for x in arms['native']['speakers']]
assert spks==['Beth','Linda','Rachel']
assert all([s['speaker'] for s in v['speakers']]==spks and
           [len(c['generated']) for c in v['batches']]==[2,1] for v in arms.values())
seal=dict(utc=datetime.now(timezone.utc).isoformat(),sha256={p.name:digest(p) for p in files})
sealpath=out/'hypothesis-seal.json'
if sealpath.exists():
    assert json.loads(sealpath.read_bytes())['sha256']==seal['sha256']
else:
    dump(sealpath.name,seal)
def inputs(b,drop_mask):
    return ({k:v for k,v in b['inputs'].items() if not(drop_mask and k=='stno_mask')},b['options'])
def same_inputs(a,b,drop_mask):
    return all(inputs(x,drop_mask)==inputs(y,drop_mask) for x,y in zip(arms[a]['batches'],arms[b]['batches']))
def load_masks(arm):
    return np.concatenate([np.load(out/f'{arm}-batch-{n}-stno.npz')['classes'] for n in range(2)],axis=0)
native,turn,word=(load_masks(a) for a in names)
valid=700
changed=native!=word
control=dict(
    whole_turn_model_inputs_identical=same_inputs('native','turn',False),
    whole_turn_raw_sequences_identical=[b['raw_sequences'] for b in arms['native']['batches']]==[b['raw_sequences'] for b in arms['turn']['batches']],
    whole_turn_rows_identical=arms['native']['speakers']==arms['turn']['speakers'],
    reconstructed_masks_identical=bool(np.array_equal(native,turn)),
    non_mask_model_inputs_identical_B=same_inputs('native','word',True),
    mask_valid_frames=valid,padded_frames=native.shape[1]-valid,
    unique_valid_times_changed=int(changed[:,:valid].any(axis=0).sum()),
    padding_changes=int(changed[:,valid:].sum()),
    changed_valid_frames_by_target=dict(zip(spks,changed[:,:valid].sum(axis=1).tolist())),
    class_order=['silence','target only','other only','overlap with target'],
    valid_frame_transitions_by_target={s:np.bincount(4*native[i,:valid]+word[i,:valid],minlength=16).reshape(4,4).tolist() for i,s in enumerate(spks)}
)
control['unchanged_control_pass']=all(control[k] for k in ['whole_turn_model_inputs_identical','whole_turn_raw_sequences_identical','whole_turn_rows_identical','reconstructed_masks_identical'])
control['manipulation_control_pass']=control['non_mask_model_inputs_identical_B'] and control['unique_valid_times_changed']>0 and not control['padding_changes']
# Only now open the lexical fields of the original ASR cut for scoring.
inputs_meta=json.loads((out/'input.json').read_bytes())
lo,hi=inputs_meta['crop_samples']
with gzip.open(inputs_meta['manifest']) as stream:
    cut=next(c for c in map(json.loads,stream) if c['id']=='sdm_MTG_32069_sc_plaza_0-61')
session=cut['id']
norm=get_text_norm('whisper_nsf')
rows=[]
for s in sorted(cut['supervisions'],key=lambda s:s['start']):
    a=round(s['start']*16000)
    b=a+round(s['duration']*16000)
    if lo<=a<b<=hi:
        rows.append(dict(session_id=session,speaker=s['speaker'],start_time=a/16000,end_time=b/16000,words=norm(s['text'])))
    else:
        assert b<=lo or a>=hi
assert len(rows)==7 and set(spks)=={r['speaker'] for r in rows}
ref=meeteval.io.SegLST(rows)
dump('reference-normalized.json',rows)
def counts(wer):
    return {k:getattr(wer,k) for k in ('errors','length','insertions','deletions','substitutions','error_rate')}
results={}
for name,data in arms.items():
    hyp=meeteval.io.SegLST([dict(session_id=session,speaker=s['speaker'],start_time=lo/16000,end_time=hi/16000,
                                  words=norm(s['official_text'])) for s in data['speakers']])
    cp=meeteval.wer.cpwer(ref,hyp)[session]
    targets={}
    for i,s in enumerate(data['speakers']):
        speaker=s['speaker']
        reference=' '.join(r['words'] for r in rows if r['speaker']==speaker)
        h=hyp.segments[i]['words']
        a_ids=arms['native']['speakers'][i]['ids']
        ids=s['ids']
        diff=next((i for i,(a,b) in enumerate(zip(a_ids,ids)) if a!=b),None)
        if diff is None and len(ids)!=len(a_ids):
            diff=min(len(ids),len(a_ids))
        targets[speaker]=dict(reference=reference,hypothesis=h,official_text=s['official_text'],
                              continuation=s['continuation'],same_speaker=counts(siso_word_error_rate(reference,h)),
                              new_tokens=len(ids),eos=s['eos'],first_different_token_vs_native_zero_based=diff)
    results[name]=dict(cpwer=counts(cp),assignment=cp.assignment,targets=targets)
d_err=results['word']['cpwer']['errors']-results['native']['cpwer']['errors']
outcome=dict(controls=control,results=results,delta_word_minus_native_errors=d_err,
             delta_word_minus_native_percentage_points=100*d_err/results['native']['cpwer']['length'])
dump('scores.json',outcome)
print(json.dumps(dict(cpwer={k:v['cpwer'] for k,v in results.items()},controls=[control['unchanged_control_pass'],control['manipulation_control_pass']],delta_errors=d_err)))
