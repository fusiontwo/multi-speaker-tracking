"""Compare real TS-ASR input tensors, generated tokens, complete transcripts and scores for the CUDA CTC recurrence."""
import ast
import csv
import json
from pathlib import Path
import re

import numpy as np

from verify_dicow_batch_checkpoints import base,root,sha,read,check_trace


def scored(decode):
    table,=decode.rglob('all_session_wer.csv')
    with table.open() as stream:
        rows=list(csv.DictReader(stream))
    outputs={}
    for row in rows:
        uid=row['session_id']
        files=table.parent/'wer'/uid
        outputs[uid]={k.name:sha(k) for k in files.glob('*.json')}
        for key in tuple(row):
            if key.endswith('_json'):
                path=Path(row[key])
                assert path.is_file() and sha(path)==outputs[uid][path.name]
                row[key]=path.name
    return rows,outputs


def elapsed(decode):
    if decode.name=='decode':
        log=decode.parent/'decode.log'
        expected=1
    else:
        worker={'dicow-batch-checkpoint-ami-raw-v2':'boot-dicow-batch-checkpoint-pilot-20261127T023339',
                'dicow-cuda-ctc-ami-raw':'boot-dicow-cuda-ctc-official-ami-pilot-*',
                'dicow-cuda-ctc-lsmix-pair':'boot-dicow-cuda-ctc-lsmix-pair-*'}[decode.name]
        log,=(root/'logs').glob(worker+'.log')
        expected=2 if decode.name=='dicow-batch-checkpoint-ami-raw-v2' else 1
        assert str(decode) in read(log.with_suffix('.json'))['command'] or str(decode.name) in read(log.with_suffix('.json'))['command']
    metrics=re.findall(r'(?m)^Metrics (\{[^\r\n]+\})\s*$',log.read_text())
    assert len(metrics)==expected
    values=ast.literal_eval(metrics[0])
    return next(v for k,v in values.items() if k.endswith('_runtime'))


def verify():
    out=root/'outputs'
    cases=[
        ('ami',out/'dicow-batch-checkpoint-ami-raw-v2',out/'dicow-cuda-ctc-ami-raw',
         out/'dicow-batch-checkpoint-ami-control-v2/steps',out/'dicow-cuda-ctc-ami-control/steps',2),
        ('lsmix',out/'dicow-native-order-pilot/group-00000/attempt-001/decode',out/'dicow-cuda-ctc-lsmix-pair',
         out/'dicow-independent-lsmix-1-oracle-native/group-00000/speaker-batches',out/'dicow-cuda-ctc-lsmix-control/steps',1)]
    report=[]
    for name,baseline,new,native_steps,steps,n in cases:
        trace=check_trace(new,steps,n)
        assert all(r['mode']=='raw' for r in trace)
        runtime,control=read(new/'runtime.json'),read(baseline/'runtime.json')
        assert runtime['python']==control['python'] and runtime['weights']==control['weights'] and runtime['git']==control['git']
        code=sha(base/'recipes/dicow_ctc_recurrence.py')
        assert runtime['cuda_recurrence_sha256']==code
        assert runtime['ctc_implementation_sha256']==sha(Path(runtime['source'])/'src/models/dicow/decoding.py')
        assert control['ctc_implementation_sha256']==sha(Path(control['source'])/'src/models/dicow/decoding.py')
        matches=[]
        for i in range(n):
            paths=[f/f'{i:05d}.npz' for f in (native_steps,steps)]
            receipts=[read(p.with_suffix('.json')) for p in paths]
            assert all(r['sha256']==sha(p) for r,p in zip(receipts,paths))
            assert receipts[0]['request']==receipts[1]['request']
            with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
                assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
                shapes={k:list(a[k].shape) for k in a.files}
            matches.append(dict(batch=i,reference_origin=receipts[0]['raw_run'],input_sha256=sha(paths[0].with_suffix('.json')),
                                saved_npz_sha256=[sha(p) for p in paths],arrays=shapes))
        ref_scores,ref_files=scored(baseline)
        new_scores,new_files=scored(new)
        assert ref_scores==new_scores and ref_files==new_files
        raw_checks=read(new/'ctc-recurrence.json')
        assert len(raw_checks['checks'])==5 and raw_checks['calls']>=5 and [v['call'] for v in raw_checks['checks']]==list(range(1,6))
        report.append(dict(corpus=name,baseline=str(baseline),optimized=str(new),batches=matches,products=ref_files,
                           reference_runtime=control,optimized_runtime=runtime,real_ctc_states=raw_checks,
                           scores=new_scores,official_seconds=elapsed(baseline),optimized_seconds=elapsed(new)))
    dest=base/'evidence/inputs/dicow-cuda-ctc-raw-pilots.json'
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(dict(scope='30-second AMI and first two LibriSpeechMix raw recordings. Floating states and model output equivalence tested before full evaluations.',runs=report),indent=2)+'\n')
    tmp.replace(dest)
    print([(r['corpus'],r['real_ctc_states']['calls'],r['official_seconds'],r['optimized_seconds']) for r in report],flush=True)


if __name__=='__main__':
    verify()
