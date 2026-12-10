"""Compare the same original Table 3 batch with the repository's pinned and local PyTorch runtimes."""
import argparse
import ast
import csv
import fcntl
import gzip
import json
import os
from pathlib import Path
import re
import subprocess

import yaml
from dixtral_asr_runs import base, root, native_group, roster, sha

inputs=base/'evidence/inputs'
fields=('cp_errors','cp_length','cp_insertions','cp_deletions','cp_substitutions')


def read(path):
    return json.loads(path.read_bytes())


def inspect(folder):
    path=folder/'decode.log'
    if not path.is_file():
        return None
    log=path.read_text(errors='replace')
    metrics=re.findall(r'^Metrics (\{[^\n]+\})$',log,re.M)
    if not metrics:
        return None
    assert len(metrics)==1
    elapsed=ast.literal_eval(metrics[0])
    table,=(folder/'decode').rglob('all_session_wer.csv')
    with table.open() as f:
        rows=list(csv.DictReader(f))
    totals={key:sum(int(r[key]) for r in rows) for key in fields}
    prefix='test_first-natural-batch_'
    assert all(elapsed[prefix+key]==value for key,value in totals.items())
    assert 'All model checkpoint weights were used' in log and 'All the weights of DixtralForConditionalGeneration were initialized' in log
    run=read(folder/'runtime.json')
    config=yaml.safe_load((folder/'hydra/.hydra/config.yaml').read_bytes())
    assert config['training']['per_device_eval_batch_size']==2 and config['training']['generation_num_beams']==1
    assert config['data']['eval_text_norm']=='whisper_nsf'
    hypotheses={}
    for r in rows:
        uid=r['session_id']
        row=table.parent/'wer'/uid
        hypotheses[uid]=dict(reference=sha(row/'ref.json'),hypothesis=sha(row/'tcp_wer_hyp.json'),
                             errors={k:int(r[k]) for k in fields})
    return dict(runtime=run, runtime_sha256=sha(folder/'runtime.json'),log_sha256=sha(path),native_csv_sha256=sha(table),
                seconds=elapsed[prefix+'runtime'],totals=totals,rows=hypotheses)


def compare(mode):
    key='LibriSpeechMix 1 speaker'
    protocol=read(inputs/'dixtral-asr-protocol.json')
    spec=protocol['table_3'][key]
    manifest=root/'data/manifests'/spec['manifest']
    assert sha(manifest)==spec['cutset_sha256']
    cuts=roster(manifest)
    pilot=cuts[:2]
    ids=[s['recording']['id'] for s in pilot]
    saved={}
    for role,env in [('primary','dixtral-gpu'),('independent','dixtral-independent')]:
        parent=root/'outputs'/f'dixtral-asr-lsmix-1-{role}/group-00000'
        receipt,=parent.glob('attempt-*/completed.json')
        checked=native_group(receipt.parent,cuts[:32],protocol['checkpoint_revision'],env)
        assert checked==read(receipt)
        saved[role]=dict(receipt_sha256=sha(receipt),python=read(receipt.parent/'runtime.json')['python'],
                         pairs={uid:checked['transcript_sha256'][uid] for uid in ids})
    assert saved['primary']['pairs']==saved['independent']['pairs']
    for name,digest in protocol['weights'].items():
        assert sha(root/'models/dixtral'/name)==digest
    lock=read(inputs/'librispeech-test-clean.json')['files']
    raw={}
    for cut,uid in zip(pilot,ids,strict=True):
        source,=cut['recording']['sources']
        path=Path(source['source'])
        assert path.stem==uid
        raw[uid]=sha(path)
        assert raw[uid]==lock[str(path.relative_to(root/'data/libri-verified'))]
    work=root/'outputs/dixtral-torch210-control'
    work.mkdir(exist_ok=True)
    data=work/'first-natural-batch.jsonl.gz'
    content=gzip.compress(''.join(json.dumps(c)+'\n' for c in pilot).encode(),mtime=0)
    if not data.is_file():
        with data.open('xb') as stream:
            stream.write(content)
    assert roster(data)==pilot
    if mode=='cuda':
        installed=Path(f'/dev/shm/dixtral-torch210-{os.getuid()}')
        assert read(installed/'runtime.json')['torch']=='2.10.0+cu128'
        jobs=[('cuda210',installed/'venv/bin/python','2.10.0+cu128')]
    else:
        jobs=[('cpu28',root/'env/dixtral-independent/bin/python','2.8.0'),('cpu210',root/'env/dixtral/bin/python','2.10.0+cpu')]
    report={}
    for tag,python,expected in jobs:
        parent=work/tag
        parent.mkdir(exist_ok=True)
        attempts=sorted(parent.glob('attempt-*'))
        completed=[folder for folder in attempts if inspect(folder)]
        if completed:
            out,=completed
        else:
            out=parent/f'attempt-{len(attempts)+1:03d}'
            out.mkdir()
            env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',DIXTRAL_PYTHON=str(python))
            if mode=='cuda':
                env.update(DIXTRAL_TRACE_ASR_TOKENS='1')
            if mode=='cpu':
                env.update(CUDA_VISIBLE_DEVICES='',DIXTRAL_CPU_LOAD_BF16_CONTROL='1')
            with (out/'decode.log').open('x') as log:
                subprocess.run(['bash',str(base/'recipes/dixtral_asr.sh'),str(data),str(out)],
                               env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        row=inspect(out)
        assert row is not None and row['runtime']['packages']['torch']==expected
        assert row['runtime']['python']==str(python) and row['runtime']['device']==mode
        assert row['runtime']['source_modified']==(mode=='cpu') and row['runtime']['inputs']==sha(data)
        assert row['runtime']['checkpoint']==protocol['checkpoint_revision'] and row['rows'].keys()==set(ids)
        for uid,pred in row['rows'].items():
            assert pred['reference']==saved['primary']['pairs'][uid][0]
            pred['identical_to_existing_cuda28']=pred['hypothesis']==saved['primary']['pairs'][uid][1]
        report[tag]=dict(attempt=str(out.relative_to(root)),**row)
    evidence=dict(mode=mode,source=protocol['dixtral_commit'],weights=protocol['weights'],
                  normalized_reference_sha256=sha(inputs/'dixtral-lsmix1-references-2.json'),
                  manifest_sha256=sha(manifest),native_batch_sha256=sha(data),audio=raw,cuda28=saved,
                  runs=report,scope='First two published single-speaker cuts, one original evaluation minibatch. No aggregate score.')
    if mode=='cuda':
        evidence['runtime_lock_sha256']=sha(base/'locks/dixtral-torch210-cuda.json')
    path=inputs/f'dixtral-torch-version-{mode}-pilot.json'
    if path.is_file():
        assert read(path)==evidence
    else:
        tmp=path.with_suffix('.pending')
        tmp.write_text(json.dumps(evidence,indent=2)+'\n')
        tmp.replace(path)
    print({tag:r['totals'] for tag,r in report.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('cpu','cuda'))
    mode=p.parse_args().mode
    if mode=='cuda':
        with (root/'large-gpu.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            compare(mode)
    else:
        compare(mode)
