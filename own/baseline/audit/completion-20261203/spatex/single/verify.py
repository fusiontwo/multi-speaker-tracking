"""Independently rebuild the epoch selection and check final source-association and angular records."""
import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DB=HERE/'population.sqlite'
config=ROOT/'.artifacts/outputs/spatex-fixed4-retrain-20261202/run/config.json'
cfg=json.loads(config.read_bytes())
seed=cfg['random_seed']
speaker_root=Path(cfg['train_data']['input_dir'])/'train-clean-100'
source=cfg['train_data']['num_samples']
mod=(2**63)-1
a=6364136223846793005
b=1442695040888963407
positions=[]
for epoch,count in enumerate((3600,2400)):
    g=torch.Generator().manual_seed((((seed*a+epoch*b)%mod)*a)%mod)
    torch.empty((),dtype=torch.int64).random_(generator=g)
    positions.extend((epoch,i) for i in torch.randperm(source,generator=g)[:count].tolist())
with sqlite3.connect(f'file:{DB}?mode=ro',uri=True) as db:
    assert db.execute('pragma integrity_check').fetchall()==[('ok',)]
    rows=db.execute('select pos,fp,data from checks order by pos').fetchall()
assert len(rows)==len(positions)==6000
totals=Counter()
ranks=Counter()
identities=set()
angles=[]
all_frames=0
for (pos,fp,raw),(epoch,index) in zip(rows,positions,strict=True):
    row=json.loads(raw)
    assert pos==totals['scenes'] and row['epoch']==epoch and row['index']==index
    assert row['sample_seed']==(seed*a+epoch*b+index*22695477)%mod
    paths=row['paths']
    ids=[p.split('-') for p in paths]
    for name,(talker,chapter,_) in zip(paths,ids,strict=True):
        if name not in identities:
            assert any((speaker_root/talker/chapter/(name+s)).is_file() for s in ('.flac','.wav'))
            identities.add(name)
    binding=ids[0][0]==ids[1][0] and paths[0]!=paths[1] and len(set(x[0] for x in (ids[0],ids[2],ids[3])))==3
    assert binding==row['binding_ok']
    errors=[abs(math.remainder(x-y,360)) for x,y in zip(row['physical'],row['requested'],strict=True)]
    assert all(abs(e-f)<1e-10 for e,f in zip(errors,row['physical_error'],strict=True))
    if max(errors)>1e-8:
        assert max(row['fixed_error'])<1e-8
        totals['repaired_scene']+=1
    totals['scenes']+=1
    totals['requested_target_clipped']+=errors[0]>1e-8
    totals['target_integer_bin_changed']+=round(row['physical'][0])%360!=round(row['requested'][0])%360
    totals['speaker_binding_fail']+=not binding
    totals['waveform_binding_fail']+=not row['source_ok']
    totals['loss_mask_fail']+=not row['mask_ok']
    totals['cue_fail']+=row['cue_error']>3e-5
    totals['activity_frame_disagreements']+=row['activity_disagreements']
    totals['sir_failure']+=row['sir_metadata_disagreement']>.01
    ranks[row['target_rank']]+=1
    angles.append(errors[0])
    all_frames+=row['activity_frames']
assert len({r[1] for r in rows})==1
pop=json.loads((HERE/'population.json').read_bytes())
assert pop['complete']==6000 and pop['fingerprint']==rows[0][1]
for report_name,count_name in [('rendered_target_mismatch','requested_target_clipped'),('changed_target_degree_bin','target_integer_bin_changed'),
        ('corrected_geometry_cases','repaired_scene'),('speaker_errors','speaker_binding_fail'),('source_errors','waveform_binding_fail'),
        ('activity_errors','activity_frame_disagreements')]:
    assert sum(r[report_name] for r in pop['epochs'].values())==totals[count_name]
with DB.open('rb') as f:
    db_hash=hashlib.file_digest(f,'sha256').hexdigest()
result=dict(scenes=dict(totals),activity_frames=all_frames,source0_loudness_rank=dict(ranks),max_original_target_error_deg=max(angles),
            distinct_utterances=len(identities),db_sha256=db_hash,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),verified=True)
tmp=HERE/'verified.tmp'
tmp.write_text(json.dumps(result,indent=2)+'\n')
tmp.replace(HERE/'verified.json')
