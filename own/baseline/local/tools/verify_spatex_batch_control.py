"""Compare eight raw matched-scene estimates at the released batch size and at batch size two."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from verify_spatex_recovered_tables import base,evidence,metrics,read,root,sha,work


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(device):
    subset='3_var_match'
    pilot=work/('table-default-batch-'+device)/subset/'8'
    reference=work/('table-'+device)/subset/'500'
    default=read(pilot/'completed.json')
    cfg=read(pilot/'command.json')
    standard=read(reference/'command.json')
    for key in ('python','torch','device','source_commit','checkpoint_sha256','input_hash_manifest','configuration_sha256'):
        assert standard[key]==cfg[key]
    assert '--eval_batch_size' not in cfg['command'] and standard['command'][standard['command'].index('--eval_batch_size')+1]=='2'
    assert sha(pilot/'command.json')==default['command_sha256']
    assert sha(pilot/default['csv'])==default['csv_sha256']
    left={r['sample_id']:r for r in csv.DictReader((pilot/default['csv']).read_text().splitlines())}
    assert set(left)==set(default['waveforms'])=={f'{i:06}' for i in range(8)}
    original=read(evidence/'spatex-scene-channels.json')
    data=subprocess.check_output(['git','-C',root/'src/spatex','show',original['author_commit']+':'+original['subsets'][subset]['author_file']])
    assert digest(data)==original['subsets'][subset]['author_csv_sha256']
    author={r['sample_id']:r for r in csv.DictReader(io.StringIO(data.decode()))}
    src=root/'src/spatex'
    loader=(src/'src/training/run_testsets.py').read_text()
    assert "parser.add_argument('--eval_batch_size', type=int, default=8)" in loader
    assert read(src/'configs/spatex_variable.json')['eval_batch_size']==8
    if (reference/'completed.json').exists():
        ref=read(reference/'completed.json')
        assert sha(reference/ref['csv'])==ref['csv_sha256']
        smaller={r['sample_id']:r for r in csv.DictReader((reference/ref['csv']).read_text().splitlines())}
        old={uid:{k:float(v[k]) for k in metrics} for uid,v in smaller.items()}
        ref_hashes={uid:r['file_sha256'] for uid,r in ref['waveforms'].items()}
    else:
        assert device=='cpu'
        prefix=read(evidence/'spatex-recovered-signals-16.json')[subset]
        assert prefix['raw_command_sha256']==sha(reference/'command.json')
        old={uid:{k:v['metrics'][k]['reproduced'] for k in metrics} for uid,v in prefix['rows'].items()}
        ref_hashes={uid:r['raw_wave_sha256'] for uid,r in prefix['rows'].items()}
    rows=[]
    for uid in sorted(left):
        right=reference/'waveforms'/(uid+'.npz')
        assert ref_hashes[uid]==sha(right)
        left_file=pilot/'waveforms'/(uid+'.npz')
        assert default['waveforms'][uid]['file_sha256']==sha(left_file)
        with np.load(left_file,allow_pickle=False) as h: a=h['output']
        with np.load(right,allow_pickle=False) as h: b=h['output']
        assert a.shape==b.shape and a.shape==(int(author[uid]['n_valid_mics']),16000)
        values={k:dict(author=float(author[uid][k]),batch2=old[uid][k],batch8=float(left[uid][k])) for k in metrics}
        rows.append(dict(scene=uid,estimate_shape=list(a.shape),scalar_samples=int(a.size),
                         equal_samples=int(np.count_nonzero(a==b)),max_abs=float(np.abs(a-b).max()),
                         batch2_sha256=sha(right),batch8_sha256=sha(left_file),metrics=values))
    delta={k:dict(mean_batch8_minus_batch2=float(np.mean([r['metrics'][k]['batch8']-r['metrics'][k]['batch2'] for r in rows])),
                  max_abs_batch8_minus_batch2=float(np.max([abs(r['metrics'][k]['batch8']-r['metrics'][k]['batch2']) for r in rows]))) for k in metrics}
    result=dict(source_commit=cfg['source_commit'],checkpoint_sha256=cfg['checkpoint_sha256'],
                default_batch_receipt_sha256=sha(pilot/'completed.json'),original_command_sha256=sha(reference/'command.json'),
                author_csv_sha256=digest(data),device=device,rows=rows,metric_changes=delta,
                scope='First eight in the released order, same raw scenes, model, device and precision policy. The original paper export has no batch-size metadata.')
    (evidence/f'spatex-batch-control-{device}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(device,sum(r['equal_samples'] for r in rows),sum(r['scalar_samples'] for r in rows),delta[metrics[0]],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device',choices=('cpu','cuda'))
    verify(parser.parse_args().device)
